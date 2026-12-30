"""FlashAttention source discovery uses the shared transactional loader."""
import sys
from types import ModuleType

import pytest

from jittor.compat.shim.backends import flash_attention


@pytest.mark.parametrize("supported", [True, False])
def test_source_resolution_preserves_the_installed_backend_on_a_miss(tmp_path, monkeypatch, supported):
    name = "flashattn_jittor"
    installed = ModuleType(name)
    installed.__file__ = str(tmp_path / "installed.py")
    monkeypatch.setitem(sys.modules, name, installed)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(flash_attention, "_LAST_ERROR", None)
    original = sys.path.copy()
    root = tmp_path / "source"
    package = root / name
    package.mkdir(parents=True)
    public = "flash_attn_func" if supported else "unrelated"
    (package / "__init__.py").write_text(f"def {public}(x): return x\n", encoding="utf-8")

    loaded = flash_attention._load_from_source_root(str(root))
    if supported:
        assert loaded is sys.modules[name] and loaded is not installed
        assert loaded.flash_attn_func(installed) is installed
    else:
        assert loaded is None
        assert sys.modules[name] is installed
        assert sys.path == original
        # last_error() would trigger a fresh global search on an idle loader.
        assert "no flash-attn entry points" in flash_attention._LAST_ERROR
