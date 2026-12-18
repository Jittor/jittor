"""torch.hub.load, set_dir, get_dir, list and help facade contracts."""

import os
import tempfile

import pytest
import torch


def _write_sample_repo(root):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "helper_mod.py"), "w", encoding="utf-8") as fh:
        fh.write("SCALE = 3\n")
    with open(os.path.join(root, "hubconf.py"), "w", encoding="utf-8") as fh:
        fh.write(
            'dependencies = ["torch"]\n'
            "import helper_mod\n"
            "def demo_model(value=2, bias=1):\n"
            '    """Demo hub entrypoint docstring."""\n'
            "    return value * helper_mod.SCALE + bias\n"
        )


def test_torch_hub_local_load_and_dir_override():
    prev_dir = torch.hub.get_dir()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_hub = os.path.join(tmpdir, "custom_hub")
            torch.hub.set_dir(custom_hub)
            assert torch.hub.get_dir() == custom_hub

            local_repo = os.path.join(tmpdir, "local_repo")
            _write_sample_repo(local_repo)

            result = torch.hub.load(local_repo, "demo_model", 4, source="local", bias=5)
            assert result == 17

            cached_github = os.path.join(custom_hub, "acme_demo_main")
            _write_sample_repo(cached_github)
            assert torch.hub.list("acme/demo", verbose=False) == ["demo_model"]
            assert "Demo hub entrypoint docstring." in torch.hub.help("acme/demo", "demo_model")
            assert torch.hub.load("acme/demo", "demo_model", 5, trust_repo=True) == 16

            with pytest.raises(RuntimeError, match="Cannot find callable"):
                torch.hub.load(local_repo, "missing_entry", source="local")
    finally:
        torch.hub.set_dir(prev_dir)


def test_torch_hub_reports_missing_dependencies():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "hubconf.py"), "w", encoding="utf-8") as fh:
            fh.write(
                'dependencies = ["_definitely_nonexistent_pkg_xyz"]\n'
                "def entry():\n"
                "    return 1\n"
            )
        with pytest.raises(RuntimeError, match="Missing dependencies"):
            torch.hub.load(tmpdir, "entry", source="local")
