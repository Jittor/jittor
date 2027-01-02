"""Regression tests for direct preadv + zero-copy safetensors loading."""

import numpy as np
import pytest
import torch

pytest.importorskip("safetensors")


def test_safetensors_all_dtypes_load_file_and_slice_exact(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    rng = np.random.default_rng(42)
    payload = {
        "f64": torch.tensor(rng.standard_normal((4, 5)).astype(np.float64)),
        "f32": torch.tensor(rng.standard_normal((4, 5)).astype(np.float32)),
        "f16": torch.tensor(rng.standard_normal((4, 5)).astype(np.float16)),
        "bf16": torch.tensor(
            rng.integers(0, 65536, size=(4, 5), dtype=np.uint16), dtype=torch.uint16
        ).reinterpret_view((4, 5), "bfloat16"),
        "i64": torch.tensor(rng.integers(-1000, 1000, size=(4, 5), dtype=np.int64)),
        "i32": torch.tensor(rng.integers(-1000, 1000, size=(4, 5), dtype=np.int32)),
        "i16": torch.tensor(rng.integers(-100, 100, size=(4, 5), dtype=np.int16)),
        "i8": torch.tensor(rng.integers(-50, 50, size=(4, 5), dtype=np.int8)),
        "u8": torch.tensor(rng.integers(0, 200, size=(4, 5), dtype=np.uint8)),
        "u16": torch.tensor(rng.integers(0, 60000, size=(4, 5), dtype=np.uint16)),
        "u32": torch.tensor(rng.integers(0, 100000, size=(4, 5), dtype=np.uint32)),
        "u64": torch.tensor(rng.integers(0, 100000, size=(4, 5), dtype=np.uint64)),
        "b": torch.tensor(rng.integers(0, 2, size=(4, 5), dtype=np.uint8).astype(np.bool_)),
        "c64": torch.tensor(
            (rng.standard_normal((3, 4)) + 1j * rng.standard_normal((3, 4))).astype(np.complex64)
        ),
        "empty_f16": torch.empty((0, 4), dtype=torch.float16),
        "empty_bf16": torch.empty((0, 4), dtype=torch.bfloat16),
        "scalar_f32": torch.tensor(3.25, dtype=torch.float32),
        "scalar_bf16": torch.tensor(
            np.array(0x3F80, dtype=np.uint16), dtype=torch.uint16
        ).reinterpret_view((), "bfloat16"),
    }

    path = tmp_path / "all_dtypes.safetensors"
    save_file(payload, str(path))

    loaded = load_file(str(path), device="cpu")
    assert set(loaded.keys()) == set(payload.keys())
    for k, expected in payload.items():
        got = loaded[k]
        assert got.dtype == expected.dtype, f"dtype mismatch for {k}"
        assert tuple(got.shape) == tuple(expected.shape), f"shape mismatch for {k}"
        assert got.device.type == "cpu"
        assert not got.requires_grad
        if expected.dtype == torch.bfloat16:
            np.testing.assert_array_equal(
                got.view(torch.int16).numpy(), expected.view(torch.int16).numpy()
            )
        else:
            np.testing.assert_array_equal(got.numpy(), expected.numpy())

    # Contiguous full slice (transformers load_shard_file pattern) + partial row slice
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        for k, expected in payload.items():
            sl = reader.get_slice(k)
            got = sl[:] if expected.ndim > 0 else sl[...]
            assert got.dtype == expected.dtype, f"slice dtype mismatch for {k}"
            assert tuple(got.shape) == tuple(expected.shape), f"slice shape mismatch for {k}"
            if expected.dtype == torch.bfloat16:
                np.testing.assert_array_equal(
                    got.view(torch.int16).numpy(), expected.view(torch.int16).numpy()
                )
            else:
                np.testing.assert_array_equal(got.numpy(), expected.numpy())
        # Hold a slice past context exit and ensure fallback open still works.
        escaped_slice = reader.get_slice("f16")

    post_exit = escaped_slice[1:3]
    np.testing.assert_array_equal(post_exit.numpy(), payload["f16"].numpy()[1:3])


def test_safetensors_loaded_tensors_are_exclusively_owned_and_writable(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    path = tmp_path / "owned.safetensors"
    orig = torch.tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
    save_file({"w": orig}, str(path))

    a = load_file(str(path))["w"]
    b = load_file(str(path))["w"]
    a.add_(100.0)
    # Mutating `a` in-place must never alias `b` or corrupt subsequent reads.
    np.testing.assert_array_equal(b.numpy(), orig.numpy())
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        c = reader.get_slice("w")[:]
        c.add_(50.0)
        d = reader.get_slice("w")[:]
    np.testing.assert_array_equal(d.numpy(), orig.numpy())


def test_safetensors_slice_reuses_open_fd_and_cuda_load(tmp_path, monkeypatch):
    import builtins
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    path = tmp_path / "multi.safetensors"
    tensors = {
        f"w{i}": torch.tensor(np.full((8, 16), float(i), dtype=np.float16))
        for i in range(10)
    }
    save_file(tensors, str(path))

    real_open = builtins.open
    open_count = 0

    def counting_open(file, *args, **kwargs):
        nonlocal open_count
        if str(file) == str(path):
            open_count += 1
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting_open)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        for i in range(10):
            got = reader.get_slice(f"w{i}")[:]
            np.testing.assert_array_equal(got.numpy(), tensors[f"w{i}"].numpy())
    # Only header open + __enter__ kept-open handle (2 opens), not 10+ per-slice opens.
    assert open_count <= 2

    if torch.cuda.is_available():
        gpu_loaded = load_file(str(path), device="cuda:0")
        for i in range(10):
            assert gpu_loaded[f"w{i}"].device.type == "cuda"
            np.testing.assert_array_equal(
                gpu_loaded[f"w{i}"].cpu().numpy(), tensors[f"w{i}"].numpy()
            )


def test_safetensors_bf16_zero_copy_view_lifetime_and_threaded_reads(tmp_path):
    import gc
    from concurrent.futures import ThreadPoolExecutor
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    rng = np.random.default_rng(7)
    raw_words = rng.integers(0, 65536, size=(16, 32), dtype=np.uint16)
    bf16_src = torch.tensor(raw_words, dtype=torch.uint16).reinterpret_view((16, 32), "bfloat16")
    payload = {f"b{i}": bf16_src for i in range(8)}
    # Save separate non-aliased copies so safetensors accepts them.
    non_aliased = {k: v.clone() for k, v in payload.items()}
    path = tmp_path / "bf16_threaded.safetensors"
    save_file(non_aliased, str(path))

    loaded = load_file(str(path), device="cpu")
    view = loaded["b0"][4:12]
    del loaded
    gc.collect()
    np.testing.assert_array_equal(view.view(torch.uint16).numpy(), raw_words[4:12])

    with safe_open(str(path), framework="pt", device="cpu") as reader:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(lambda k=f"b{i}": reader.get_slice(k)[:]) for i in range(8)]
            results = [f.result() for f in futs]
    for got in results:
        assert got.dtype == torch.bfloat16
        np.testing.assert_array_equal(got.view(torch.uint16).numpy(), raw_words)

