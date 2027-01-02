"""Loading a real ``.pt`` archive must honour the saved strides (task 7.15).

``torch.save`` does not flatten a tensor before writing it. It writes the whole
*storage* once and records, per tensor, ``(storage_offset, size, stride)``.  A
tensor that is a view -- a transpose, a slice, a column of a fused QKV matrix,
one head of an attention weight -- therefore travels as a non-contiguous
description of a larger buffer.

The reader in ``compat/torch/serialization.py`` used to take ``stride`` and drop
it: it sliced ``storage[offset:offset + numel]`` and reshaped that to ``size``.
For a contiguous tensor that is right.  For every view it silently reads a
*different* set of elements and reports success -- the checkpoint loads, the
shapes match, the numbers are wrong.

These tests build the archive by hand, in torch's on-disk format, so they need
no real torch installed. ``_write_archive`` documents that format.
"""
import io
import os
import pickle
import shutil
import tempfile
import unittest
import zipfile
from collections import OrderedDict

import numpy as np

import torch


class _Global(object):
    """A name to emit as a pickle ``GLOBAL``, e.g. ``torch.FloatStorage``.

    Callable only because ``pickle.save_reduce`` insists the reconstructor be
    callable; it is never actually called.
    """

    def __init__(self, module, name):
        self.module = module
        self.name = name
        self.__name__ = name

    def __call__(self, *args, **kwargs):  # pragma: no cover - never invoked
        raise AssertionError("marker is a name, not a function")


class _StorageRef(object):
    """The tensor payload, written once to ``data/<key>`` and referenced by id."""

    def __init__(self, key, array, storage_type):
        self.key = key
        self.array = array
        self.storage_type = storage_type
        self.location = "cpu"


class _Rebuild(object):
    """A tensor, pickled the way torch pickles one: a call to _rebuild_tensor_v2."""

    def __init__(self, storage, offset, size, stride):
        self.args = (storage, offset, tuple(size), tuple(stride), False,
                     OrderedDict())

    def __reduce__(self):
        return (_Global("torch._utils", "_rebuild_tensor_v2"), self.args)


# The C pickler has no overridable ``save``; the pure-Python one does.
class _Pickler(pickle._Pickler):
    """torch's pickling rules: storages by persistent id, names as GLOBAL."""

    def persistent_id(self, obj):
        if isinstance(obj, _StorageRef):
            return ("storage", _Global("torch", obj.storage_type), obj.key,
                    obj.location, obj.array.size)
        return None

    def save(self, obj, save_persistent_id=True):
        if isinstance(obj, _Global):
            self.write(pickle.GLOBAL
                       + (obj.module + "\n" + obj.name + "\n").encode("ascii"))
            self.memoize(obj)
            return
        return pickle._Pickler.save(self, obj, save_persistent_id)


def _write_archive(path, obj, storages, byteorder=None):
    """Write ``obj`` as torch does: ``data.pkl`` plus one file per storage."""
    buf = io.BytesIO()
    _Pickler(buf, protocol=2).dump(obj)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
        if byteorder is not None:
            zf.writestr("archive/byteorder", byteorder)
        for storage in storages:
            zf.writestr("archive/data/" + storage.key, storage.array.tobytes())


class TestLoadHonoursSavedStrides(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="jt_stride_")
        # 0..5 as float32, the storage every case below views differently.
        self.base = np.arange(6, dtype=np.float32)
        self.storage = _StorageRef("0", self.base, "FloatStorage")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _load(self, offset, size, stride, map_location=None):
        path = os.path.join(self.tmp, "ckpt.pt")
        _write_archive(path,
                       {"w": _Rebuild(self.storage, offset, size, stride)},
                       [self.storage])
        return torch.load(path, map_location=map_location)["w"]

    def test_mapping_uses_the_saved_storage_device(self):
        self.storage.location = "cuda:7"
        seen = []
        def remap(value, location):
            seen.append(location)
            return value.cpu()
        got = self._load(0, (2, 3), (3, 1), remap)
        self.assertEqual(seen, ["cuda:7"])
        np.testing.assert_array_equal(got.numpy(), self.base.reshape(2, 3))
        got = self._load(0, (2, 3), (3, 1), {"cuda:7": "cpu"})
        self.assertTrue(got.is_cpu)

    def test_a_contiguous_tensor_still_loads(self):
        # base.reshape(2, 3): offset 0, stride (3, 1)
        got = self._load(0, (2, 3), (3, 1))
        np.testing.assert_array_equal(got.numpy(), self.base.reshape(2, 3))

    def test_wide_dtype_survives_strided_rebuild(self):
        for dtype, storage_type in ((np.int64, "LongStorage"), (np.float64, "DoubleStorage")):
            with self.subTest(dtype=dtype):
                self.base = np.array([2**45+i for i in range(6)], dtype=dtype)
                self.storage = _StorageRef("0", self.base, storage_type)
                got = self._load(0, (3, 2), (1, 3))
                # torch spells a dtype `torch.int64`; the reference here is
                # NumPy's bare name, so compare on the bare name.
                self.assertEqual(str(got.dtype).replace("torch.", ""),
                                 np.dtype(dtype).name)
                np.testing.assert_array_equal(got.numpy(), self.base.reshape(2, 3).T)

    def test_byteorder_applies_to_shared_storage_before_rebuilding_views(self):
        path = os.path.join(self.tmp, "ckpt.pt")
        values = [2**48 + i for i in range(6)]
        for mark, order in ((b"big", ">"), (b"little", "<"), (None, "<")):
            with self.subTest(byteorder=mark):
                wide = _StorageRef("0", np.array(values, dtype=order + "i8"), "LongStorage")
                # Raw bfloat16 words for 1, 3.25, -2.
                words = np.array([0x3F80, 0x4050, 0xC000], dtype=order + "u2")
                bf16 = _StorageRef("1", words, "BFloat16Storage")
                _write_archive(path, [
                    _Rebuild(wide, 0, (6,), (1,)),
                    _Rebuild(wide, 1, (2, 2), (1, 3)),
                    _Rebuild(bf16, 0, (3,), (1,)),
                ], [wide, bf16], byteorder=mark)
                base, view, low = torch.load(path, map_location="cpu")
                self.assertEqual(base.tolist(), values)
                self.assertEqual(view.tolist(), [[values[1], values[4]], [values[2], values[5]]])
                self.assertEqual(view.stride(), (1, 3))
                self.assertEqual(view.storage_offset(), 1)
                self.assertEqual(base.untyped_storage().data_ptr(), view.untyped_storage().data_ptr())
                self.assertEqual(low.dtype, torch.bfloat16)
                self.assertEqual(low.tolist(), [1., 3.25, -2.])

    def test_unknown_byteorder_is_refused(self):
        path = os.path.join(self.tmp, "ckpt.pt")
        _write_archive(path, _Rebuild(self.storage, 0, (6,), (1,)),
                       [self.storage], byteorder=b"unknown")
        with self.assertRaisesRegex(ValueError, "Unknown endianness type"):
            torch.load(path, map_location="cpu")

    def test_a_transposed_view_loads_transposed(self):
        # base.reshape(2, 3).T: size (3, 2), stride (1, 3), offset 0.
        # Dropping the stride reshapes to [[0,1],[2,3],[4,5]] -- same shape,
        # every element in the wrong place.
        got = self._load(0, (3, 2), (1, 3))
        np.testing.assert_array_equal(got.numpy(), self.base.reshape(2, 3).T)

    def test_a_column_slice_loads_its_own_columns(self):
        # base.reshape(2, 3)[:, 1:]: size (2, 2), stride (3, 1), offset 1.
        # Dropping the stride yields [[1,2],[3,4]] instead of [[1,2],[4,5]]:
        # the second row comes from the wrong place in the storage.
        got = self._load(1, (2, 2), (3, 1))
        np.testing.assert_array_equal(got.numpy(), self.base.reshape(2, 3)[:, 1:])

    def test_a_strided_row_selection_loads_every_other_row(self):
        # base.reshape(3, 2)[::2]: size (2, 2), stride (4, 1), offset 0.
        got = self._load(0, (2, 2), (4, 1))
        np.testing.assert_array_equal(got.numpy(), self.base.reshape(3, 2)[::2])

    def test_a_scalar_view_reads_its_own_element(self):
        got = self._load(4, (), ())
        # jittor has no 0-d Var yet (task 2.05), so shape is (1,) here; what
        # this pins is *which* element of the storage was read.
        self.assertEqual(got.numpy().reshape(-1).tolist(), [4.0])

    def test_an_expanded_view_repeats_the_element(self):
        # torch's expand() records stride 0; every row is the same element.
        got = self._load(2, (3, 2), (0, 1))
        np.testing.assert_array_equal(
            got.numpy(), np.array([[2., 3.], [2., 3.], [2., 3.]], np.float32))

    def test_a_description_that_runs_past_the_storage_is_refused(self):
        # Silently short-reading here is how a truncated or mismatched
        # checkpoint used to become wrong numbers.
        with self.assertRaises(pickle.UnpicklingError) as caught:
            self._load(0, (3, 3), (3, 1))
        self.assertIn("storage", str(caught.exception).lower())

    def test_a_negative_stride_is_refused(self):
        with self.assertRaises(pickle.UnpicklingError):
            self._load(5, (3,), (-1,))

    def test_legacy_non_zip_pickle_returns_torch_tensor_with_layout(self):
        """Legacy PyTorch 1.x non-zip pickles must yield torch.Tensor, not raw Var."""
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)

        class _LegacyPickler(_Pickler):
            def persistent_id(self, obj):
                if isinstance(obj, _StorageRef):
                    return ("storage", _Global("torch", obj.storage_type), obj.key, obj.location, int(obj.array.size), None)
                return None

        buf = io.BytesIO()
        pickle.dump(0x1950a86a20f9469cfc6c, buf, protocol=2)
        pickle.dump(1001, buf, protocol=2)
        pickle.dump({"protocol_version": 1001, "little_endian": True, "type_sizes": {"short": 2, "int": 4, "long": 8}}, buf, protocol=2)
        ref = _StorageRef("0", arr.reshape(-1), "FloatStorage")
        payload = {
            "contiguous": _Rebuild(ref, 0, (2, 3), (3, 1)),
            "transposed": _Rebuild(ref, 0, (3, 2), (1, 3)),
        }
        _LegacyPickler(buf, protocol=2).dump(payload)
        pickle.dump(["0"], buf, protocol=2)
        buf.write(np.int64(arr.size).tobytes())
        buf.write(arr.tobytes())
        raw = buf.getvalue()

        path = os.path.join(self.tmp, "legacy_expect.pkl")
        with open(path, "wb") as fh:
            fh.write(raw)

        for source in (path, io.BytesIO(raw)):
            got = torch.load(source, weights_only=True)
            self.assertIsInstance(got["contiguous"], torch.Tensor)
            self.assertIsInstance(got["transposed"], torch.Tensor)
            self.assertEqual(got["contiguous"].layout, torch.strided)
            self.assertEqual(got["transposed"].layout, torch.strided)
            self.assertEqual(got["contiguous"].device.type, "cpu")
            torch.testing.assert_close(got["contiguous"], torch.tensor(arr))
            torch.testing.assert_close(got["transposed"], torch.tensor(arr.T))

        # Ambient device context must not override deserialization into meta/cuda.
        with torch.device("meta"):
            got_under_meta = torch.load(path, weights_only=True)
        self.assertIsInstance(got_under_meta["contiguous"], torch.Tensor)
        self.assertEqual(got_under_meta["contiguous"].device.type, "cpu")
        torch.testing.assert_close(got_under_meta["contiguous"], torch.tensor(arr))

        if torch.cuda.is_available():
            got_cuda = torch.load(path, map_location="cuda", weights_only=True)
            self.assertIsInstance(got_cuda["contiguous"], torch.Tensor)
            self.assertEqual(got_cuda["contiguous"].device.type, "cuda")
            self.assertEqual(got_cuda["contiguous"].layout, torch.strided)
            torch.testing.assert_close(got_cuda["contiguous"].cpu(), torch.tensor(arr))


if __name__ == "__main__":
    unittest.main()
