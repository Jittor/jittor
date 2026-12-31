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
            assert torch.hub.list("acme/demo", verbose=False, trust_repo=True, skip_validation=True) == ["demo_model"]
            assert "Demo hub entrypoint docstring." in torch.hub.help("acme/demo", "demo_model", skip_validation=True)
            assert torch.hub.load("acme/demo", "demo_model", 5, skip_validation=True) == 16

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


def test_hub_scoped_imports(tmp_path, monkeypatch):
    import sys
    import types

    saved = types.ModuleType("helper_mod")
    monkeypatch.setitem(sys.modules, "helper_mod", saved)
    before = sys.path[:]
    for i in (3, 7):
        root = tmp_path / str(i)
        root.mkdir()
        (root / "helper_mod.py").write_text(f"SCALE = {i}")
        (root / "hubconf.py").write_text(
            "def demo():\n import helper_mod\n return helper_mod.SCALE\n"
            "def fail():\n import helper_mod\n raise RuntimeError('entry failed')\n")
        assert torch.hub.load(root, "demo", source="local", trust_repo=False) == i
        assert sys.modules["helper_mod"] is saved and sys.path == before
        with pytest.raises(RuntimeError, match="entry failed"):
            torch.hub.load(root, "fail", source="local")
        assert sys.modules["helper_mod"] is saved and sys.path == before
        (root / "hubconf.py").write_text("import helper_mod\nraise ValueError('bad import')")
        with pytest.raises(ValueError, match="bad import"):
            torch.hub.load(root, "demo", source="local")
        assert sys.modules["helper_mod"] is saved and sys.path == before


def test_hub_trust_validation_and_publication(tmp_path, monkeypatch):
    import sys
    import zipfile
    from jittor.compat.torch.installers import utilities as hub

    monkeypatch.setattr(hub, "_HUB_DIR_OVERRIDE", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", None)
    name = "acme/demo:main"
    sha = "a" * 40
    downloads = []

    def download(url, dst, **kwargs):
        downloads.append((url, dst))
        with zipfile.ZipFile(dst, "w") as archive:
            archive.writestr("root/hubconf.py" if len(downloads) == 1 else "root/bad", "def run(): return 4")

    monkeypatch.setattr(hub, "_download_url_to_file", download)
    monkeypatch.setattr(hub, "_hub_github_api", lambda owner, repo, suffix: [
        {"name": "main", "commit": {"sha": sha}}])
    for trust in (False, "check", None):
        with pytest.raises(RuntimeError, match="lost sys.stdin"):
            torch.hub.load(name, "run", trust_repo=trust)
    with pytest.raises(RuntimeError, match="lost sys.stdin"):
        torch.hub.list(name)
    with pytest.raises(RuntimeError, match="lost sys.stdin"):
        torch.hub.help(name, "run")
    assert not downloads
    assert torch.hub.load(name, "run", trust_repo=True) == 4
    assert downloads[0][0].endswith(sha)
    assert (tmp_path / "trusted_list").read_text().splitlines() == ["acme_demo"]
    with pytest.raises(RuntimeError, match="lost sys.stdin"):
        torch.hub.list(name, trust_repo=False)
    with pytest.raises(ValueError, match="branch or tag"):
        torch.hub.list("acme/demo:fork")
    with pytest.raises(RuntimeError, match="hubconf.py"):
        torch.hub.list(name, force_reload=True)
    assert downloads[0][1] != downloads[1][1]
    assert torch.hub.list(name) == ["run"]


def test_hub_concurrent_refresh(tmp_path, monkeypatch):
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from jittor.compat.torch.installers import utilities as hub

    monkeypatch.setattr(hub, "_HUB_DIR_OVERRIDE", str(tmp_path))
    start = Barrier(2)
    archives = []

    def download(url, dst, **kwargs):
        archives.append(dst)
        with zipfile.ZipFile(dst, "w") as archive:
            archive.writestr("root/hubconf.py", f"def run(): return {len(archives)}")

    def load():
        start.wait(timeout=10)
        return torch.hub.load("pytorch/demo:main", "run", force_reload=True, skip_validation=True)

    monkeypatch.setattr(hub, "_download_url_to_file", download)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(load) for _ in range(2)]
        assert sorted(job.result() for job in jobs) == [1, 2]
    assert len(set(archives)) == 2
    assert torch.hub.load("pytorch/demo:main", "run", skip_validation=True) == 2
    monkeypatch.setattr(hub, "_hub_github_api", lambda *args: [
        {"name": "main", "commit": {"sha": "b" * 40}}])
    assert torch.hub.load("pytorch/demo:main", "run") == 3


def test_local_model_lazy_import_after_load(tmp_path):
    import sys

    package = tmp_path / "hub_test_dino"
    package.mkdir()
    (package / "__init__.py").write_text(
        "class Model:\n"
        "    def __init__(self, weights): self.weights = weights\n"
        "    def __call__(self, x):\n"
        "        from .layers import project\n"
        "        return project(x, self.weights)\n")
    (package / "layers.py").write_text("def project(x, weights): return x * weights\n")
    (tmp_path / "hubconf.py").write_text("from hub_test_dino import Model as dinov3_demo\n")
    before = sys.path[:]
    try:
        model = torch.hub.load(tmp_path, "dinov3_demo", source="local", weights=7)
        assert sys.path == before
        assert "hub_test_dino.layers" not in sys.modules
        assert model(3) == 21
    finally:
        sys.modules.pop("hub_test_dino.layers", None)
        sys.modules.pop("hub_test_dino", None)
