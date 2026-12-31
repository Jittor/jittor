"""Reuse a current custom-op build without writing a no-build cache."""

from types import SimpleNamespace

import pytest

from jittor.amp import grad_scaler


@pytest.fixture
def extension(monkeypatch, tmp_path):
    import jittor as jt

    compiler = SimpleNamespace(
        is_cuda=True, cache_path=str(tmp_path), jittor_path=str(tmp_path),
        backend_root=lambda path, backend: tmp_path / backend,
        build_is_allowed=lambda: False, BuildNotAllowed=jt.compiler.BuildNotAllowed,
        cuda_sdk_flags="", cuda_link_flags="",
    )
    runtime = SimpleNamespace(compiler=compiler)
    monkeypatch.setattr(grad_scaler, "_jittor", lambda: runtime)
    monkeypatch.setattr(grad_scaler, "_cuda_unscale", None)
    return runtime, tmp_path / "custom_ops" / "amp_unscale"


def _attempt():
    return grad_scaler._try_unscale([SimpleNamespace(placement_backend=1)], None, 0.5, True)


def test_cold_or_changed_wrapper_is_not_written(extension):
    runtime, directory = extension
    assert _attempt() is None
    assert not directory.exists()
    directory.mkdir(parents=True)
    header = directory / "amp_unscale_op.h"
    header.write_text("other version")
    assert _attempt() is None
    assert header.read_text() == "other version"
    assert not (directory / "amp_unscale_op.cc").exists()


def test_only_a_current_stamp_can_supply_the_kernel(extension):
    runtime, directory = extension
    directory.mkdir(parents=True)
    (directory / "amp_unscale_op.h").write_text(grad_scaler._AMP_HEADER)
    (directory / "amp_unscale_op.cc").write_text('#include "runtime/fast_ops/amp_unscale.cu"\n')

    def stale(*args, **kwargs):
        raise runtime.compiler.BuildNotAllowed("stale")

    runtime.compile_custom_ops = stale
    assert _attempt() is None
    assert grad_scaler._cuda_unscale is None

    def current(files, *, return_module, backend, extra_flags):
        assert backend == "accelerator" and return_module
        assert files[-1].endswith("amp_unscale.cu")
        return SimpleNamespace(try_amp_unscale=lambda grads, scale, inv, half: (inv, half))

    runtime.compile_custom_ops = current
    assert _attempt() == (0.5, True)
    runtime.compile_custom_ops = stale
    assert _attempt() == (0.5, True)
