"""Who owns what ``torch.__version__`` reports (task 7.14).

``import torch`` means ``torch`` IS the jittor module, so
``torch.__version__ = x`` sets ``jittor.__version__`` for every user in the
process.  The vLLM adapter used to do exactly that, from a package whose whole
staging contract is "public Jittor APIs only" -- reading a public API is public
use, writing through one is mutating the framework.

The decision now lives in the compatibility layer, which knows both numbers, as
an explicit and reversible call.  tests/structure/test_vllm_compat_structure.py
holds the other half: no staged adapter may assign to a torch/jittor attribute.
"""
import unittest
from types import ModuleType, SimpleNamespace

import pytest

from packaging.version import Version

import jittor as jt
import torch


class TestTorchApiVersionReporting(unittest.TestCase):
    #: ``__jittor_version__`` is the name the *torch namespace* carries for
    #: jittor's version; on the jittor module itself it is ``__version__``.
    def setUp(self):
        self._saved = torch.__version__
        # xdist shares a worker between files, and another test may have opted
        # into reporting the Torch API level without restoring it. This class
        # pins the *default*, so state it instead of inheriting whatever the
        # process happens to hold; the toggle is documented as reversible.
        torch.compat_report_torch_api_version(False)

    def tearDown(self):
        torch.__version__ = self._saved

    def test_by_default_version_is_jittors_own(self):
        self.assertEqual(torch.__version__, jt.__version__)
        self.assertNotEqual(torch.__version__, torch.__torch_version__)

    def test_the_torch_api_level_is_separately_available(self):
        self.assertEqual(torch.version.__version__, torch.__torch_version__)

    def test_opting_in_reports_the_api_level(self):
        got = torch.compat_report_torch_api_version(True)
        self.assertEqual(got, torch.__torch_version__)
        self.assertEqual(torch.__version__, torch.__torch_version__)

    def test_it_is_reversible(self):
        torch.compat_report_torch_api_version(True)
        got = torch.compat_report_torch_api_version(False)
        self.assertEqual(got, jt.__version__)
        self.assertEqual(torch.__version__, jt.__version__)

    def test_it_is_idempotent(self):
        first = torch.compat_report_torch_api_version(True)
        second = torch.compat_report_torch_api_version(True)
        self.assertEqual(first, second)

    def test_release_tuple_comparisons_preserve_reported_text(self):
        release = Version(jt.__version__).release
        major = release[0]
        version = torch.__version__
        self.assertIsInstance(version, str)
        self.assertEqual(str(version), jt.__version__)
        self.assertGreaterEqual(version, (major - 1,))
        self.assertLessEqual(version, (major + 1,))
        self.assertGreater(version, (major - 1,))
        self.assertLess(version, (major + 1,))
        torch.compat_report_torch_api_version(True)
        self.assertGreaterEqual(torch.__version__, Version(torch.__torch_version__).release)
        self.assertEqual(torch.compat_report_torch_api_version(False), jt.__version__)

    def test_xpu_build_flag_follows_registered_backend(self):
        self.assertIs(torch._C._has_xpu, "xpu" in jt.core.registered_backends())


    def test_public_torch_version_preserves_string_identity_and_hash(self):
        import importlib
        import pickle
        from torch.torch_version import TorchVersion

        module = importlib.import_module("torch.torch_version")
        self.assertIs(module, torch.torch_version)
        self.assertIs(module.TorchVersion, TorchVersion)
        self.assertIs(type(module.__version__), TorchVersion)
        self.assertEqual(module.internal_version, torch.__torch_version__)
        self.assertEqual(str(module.__version__), str(torch.version.__version__))
        self.assertEqual(module.__all__, ("TorchVersion",))
        self.assertEqual(TorchVersion.__module__, "torch.torch_version")
        self.assertIs(type(torch.__version__), TorchVersion)
        text = str(jt.__version__)
        self.assertIsInstance(torch.__version__, str)
        self.assertEqual(str(torch.__version__), text)
        self.assertEqual("{}".format(torch.__version__), text)
        self.assertTrue(torch.__version__.startswith(text))
        self.assertEqual(hash(torch.__version__), hash(text))
        self.assertEqual({text: "value"}[torch.__version__], "value")
        restored = pickle.loads(pickle.dumps(torch.__version__))
        self.assertIs(type(restored), TorchVersion)
        self.assertEqual(str(restored), text)

    def test_all_rich_comparisons_accept_release_tuple_string_and_version(self):
        import operator
        from packaging.version import Version
        from torch.torch_version import TorchVersion

        value = TorchVersion("2.10.0")
        operations = (operator.lt, operator.le, operator.eq,
                      operator.ne, operator.gt, operator.ge)
        expected = ((False, False, False, True, True, True),
                    (False, True, True, False, False, True),
                    (True, True, False, True, False, False))
        for inputs, answers in zip((((2, 9), "2.9", Version("2.9")),
                                    ((2, 10), "2.10", Version("2.10")),
                                    ((2, 11), "2.11", Version("2.11"))), expected):
            for other in inputs:
                with self.subTest(other=other):
                    self.assertEqual(tuple(op(value, other) for op in operations), answers)

    def test_reflected_rich_comparisons_keep_numeric_version_order(self):
        import operator
        from packaging.version import Version
        from torch.torch_version import TorchVersion

        value = TorchVersion("2.10.0")
        operations = (operator.lt, operator.le, operator.eq,
                      operator.ne, operator.gt, operator.ge)
        expected = ((True, True, False, True, False, False),
                    (False, True, True, False, False, True),
                    (False, False, False, True, True, True))
        for inputs, answers in zip((((2, 9), "2.9", Version("2.9")),
                                    ((2, 10), "2.10", Version("2.10")),
                                    ((2, 11), "2.11", Version("2.11"))), expected):
            for other in inputs:
                with self.subTest(other=other):
                    self.assertEqual(tuple(op(other, value) for op in operations), answers)

    def test_pep440_prerelease_postrelease_and_local_versions(self):
        from packaging.version import Version
        from torch.torch_version import TorchVersion

        ordered = ("2.6.0.dev1", "2.6.0a1", "2.6.0rc1", "2.6.0",
                   "2.6.0+ascend.1", "2.6.0.post1")
        for earlier, later in zip(ordered, ordered[1:]):
            self.assertLess(TorchVersion(earlier), later)
            self.assertGreater(Version(later), TorchVersion(earlier))
        self.assertEqual(TorchVersion("2.6.0"), "2.6")
        self.assertFalse(TorchVersion("2.6.0") != (2, 6))

    def test_invalid_versions_fall_back_to_string_comparison_only(self):
        import operator
        from torch.torch_version import TorchVersion

        operations = (operator.lt, operator.le, operator.eq,
                      operator.ne, operator.gt, operator.ge)
        for text, other in (("parrot", "ant"), ("2.6.0", "parrot")):
            for op in operations:
                self.assertEqual(op(TorchVersion(text), other), op(text, other))
        value = TorchVersion("2.6.0")
        self.assertIs(value.__eq__(object()), NotImplemented)
        self.assertIs(value.__ne__(object()), NotImplemented)
        with self.assertRaises(TypeError):
            value < object()
        with self.assertRaises(TypeError):
            value < ("not-a-release",)

        class BrokenIterable:
            def __iter__(self):
                raise RuntimeError("conversion failure")

        with self.assertRaisesRegex(RuntimeError, "conversion failure"):
            value >= BrokenIterable()

    def test_version_toggle_preserves_native_text_and_tuple_gate(self):
        from torch.torch_version import TorchVersion

        native_text = str(jt.__version__)
        api_text = str(torch.__torch_version__)
        api_module_text = str(torch.version.__version__)
        native = torch.compat_report_torch_api_version(False)
        self.assertIs(type(native), TorchVersion)
        self.assertEqual(str(native), native_text)
        # Compare with the Core pin declared by the frontend in this release.
        from pathlib import Path
        import re
        metadata = Path(__file__).resolve().parents[2] / "pyproject.toml"
        pins = re.findall(r'"jittor==([^"]+)"', metadata.read_text(encoding="utf-8"))
        self.assertEqual(pins, [native_text])
        self.assertFalse(native >= (2, 6))
        reported = torch.compat_report_torch_api_version(True)
        self.assertIs(type(reported), TorchVersion)
        self.assertEqual(str(reported), api_text)
        self.assertEqual(api_text, "2.11.0")
        self.assertTrue(reported >= (2, 6))
        restored = torch.compat_report_torch_api_version(False)
        self.assertIs(type(restored), TorchVersion)
        self.assertEqual(str(restored), native_text)
        self.assertEqual(str(jt.__version__), native_text)
        self.assertEqual(str(torch.__torch_version__), api_text)
        self.assertEqual(str(torch.version.__version__), api_module_text)


@pytest.mark.parametrize("rocm,nvcc,resources,cuda,hip", [
    (False, None, {}, None, None),
    (False, (12, 4, 0), {}, "12.4", None),
    (True, (12, 4, 0), {"hip_version": "6.3.12345"}, None, "6.3.12345"),
])
def test_toolkit_identity_follows_the_selected_backend(monkeypatch, rocm, nvcc,
                                                      resources, cuda, hip):
    from jittor.compat.torch.installers.cuda import bindings
    from jittor.compat.torch.context import ModuleRegistry

    compiler = SimpleNamespace(nvcc_version=nvcc, build_config=SimpleNamespace(
        has_rocm=rocm, resources=resources))
    monkeypatch.setattr(bindings, "jt", SimpleNamespace(compiler=compiler, __version__="2.0.2"))
    target = ModuleType("toolkit_version_target")
    target.__version__ = "2.0.2"
    registry = ModuleRegistry(target, modules={})
    bindings._install_version(target, registry)
    assert target.version.cuda == cuda
    assert target.version.hip == hip
    assert registry.module_map["torch.version"] is target.version
    assert target.__version__ == "2.0.2"
    assert registry.module_map["torch.__config__"] is target.__config__
    info = target.__config__.show()
    assert isinstance(info, str)
    assert "Jittor 2.0.2" in info
    assert "Torch API " + target.__torch_version__ in info
    assert "USE_MKL=OFF" in info
    if rocm:
        assert f"HIP Runtime {hip}" in info and "CUDA " not in info
    elif cuda:
        assert f"CUDA {cuda}" in info and "HIP Runtime " not in info
    else:
        assert "CPU" in info


def test_config_query_import_and_override(monkeypatch):
    import importlib

    from jittor.compat.torch.context import ModuleRegistry
    from jittor.compat.torch.installers.cuda import bindings

    config = importlib.import_module("torch.__config__")
    assert config is torch.__config__
    assert isinstance(config.show(), str)
    with pytest.raises(TypeError):
        config.show(1)

    # A fresh registry never shares or replaces another frontend's object.
    target = ModuleType("config_target")
    registry = ModuleRegistry(target, modules={})
    bindings._install_version(target, registry)
    own_config = target.__config__
    assert own_config is not config
    monkeypatch.setattr(own_config, "show", lambda: "user override")
    bindings._install_version(target, registry)
    assert target.__config__ is own_config
    assert registry.module_map["torch.__config__"] is own_config
    assert own_config.show() == "user override"


def test_version_modules_belong_to_one_registry_and_survive_reinstall(monkeypatch):
    from jittor.compat.torch.context import ModuleRegistry
    from jittor.compat.torch.installers.cuda import bindings

    compiler = SimpleNamespace(nvcc_version=(12, 4), build_config=None)
    monkeypatch.setattr(bindings, "jt", SimpleNamespace(compiler=compiler))
    target = ModuleType("local_version_target")
    registry = ModuleRegistry(target, modules={})
    bindings._install_version(target, registry)
    version, public = target.version, target.torch_version
    assert version is not torch.version
    assert public is not torch.torch_version
    assert public.TorchVersion is torch.torch_version.TorchVersion

    compiler.nvcc_version = (12, 8)
    bindings._install_version(target, registry)
    assert target.version is registry.get("torch.version") is version
    assert target.torch_version is registry.get("torch.torch_version") is public
    assert version.cuda == "12.8"
    assert "CUDA 12.8" in target.__config__.show()

    compiler.build_config = SimpleNamespace(has_rocm=True, resources={})
    with pytest.raises(RuntimeError, match="missing the HIP SDK version"):
        bindings._install_version(target, registry)
    assert version.cuda == "12.8"
    assert version.hip is None
    assert target.torch_version is public
    fresh = ModuleType("failed_version_target")
    fresh_registry = ModuleRegistry(fresh, modules={})
    with pytest.raises(RuntimeError, match="missing the HIP SDK version"):
        bindings._install_version(fresh, fresh_registry)
    assert "__torch_version__" not in vars(fresh)
    assert "__jittor_version__" not in vars(fresh)
    assert fresh_registry.get("torch.version") is None
    assert fresh_registry.get("torch.torch_version") is None


def test_foreign_version_module_is_never_replaced_or_mutated():
    from jittor.compat.torch.context import ModuleRegistry
    from jittor.compat.torch.installers.cuda import bindings

    target = ModuleType("other_target")
    foreign = ModuleType("torch.torch_version")
    previous = vars(foreign).copy()
    registry = ModuleRegistry(target, modules={"torch.torch_version": foreign})
    with pytest.raises(RuntimeError, match="torch.torch_version"):
        bindings._install_version(target, registry)
    assert registry.get("torch.torch_version") is foreign
    assert vars(foreign) == previous
    assert registry.get("torch.version") is None
    assert "__torch_version__" not in vars(target)


def test_missing_hip_build_metadata_is_not_fabricated_or_swallowed(monkeypatch):
    from jittor.compat.torch.installers.cuda import bindings
    from jittor.compat.torch.context import ModuleRegistry

    compiler = SimpleNamespace(build_config=SimpleNamespace(has_rocm=True, resources={}))
    monkeypatch.setattr(bindings, "jt", SimpleNamespace(compiler=compiler))
    target = ModuleType("missing_hip_version")
    with pytest.raises(RuntimeError, match="missing the HIP SDK version"):
        bindings._install_version(target, ModuleRegistry(target, modules={}))




def test_dual_bound_foreign_version_module_rejected_and_tx_rollback(monkeypatch):
    from jittor.compat.torch.context import ModuleRegistry
    from jittor.compat.torch.installers.cuda import bindings
    from jittor.compat.transaction import InstallTransaction

    target = ModuleType("dual_foreign_target")
    foreign = ModuleType("torch.torch_version")
    foreign.sentinel = "keep-me"
    target.torch_version = foreign
    previous = vars(foreign).copy()
    registry = ModuleRegistry(target, modules={"torch.torch_version": foreign})
    with pytest.raises(RuntimeError, match="torch.torch_version"):
        bindings._install_version(target, registry)
    assert vars(foreign) == previous
    assert target.torch_version is foreign
    assert not registry.owns("torch.torch_version")

    t2 = ModuleType("tx_version_target")
    reg2 = ModuleRegistry(t2, modules={})
    compiler = SimpleNamespace(nvcc_version=(12, 2), build_config=None)
    monkeypatch.setattr(bindings, "jt", SimpleNamespace(compiler=compiler))
    bindings._install_version(t2, reg2)
    assert t2.version.cuda == "12.2"

    compiler.nvcc_version = (12, 9)
    tx = InstallTransaction("test-version-rollback")
    tx.acquire()
    try:
        bindings._install_version(t2, reg2)
        assert t2.version.cuda == "12.9"
        tx.rollback()
    finally:
        tx.release()
    assert t2.version.cuda == "12.2"


if __name__ == "__main__":
    unittest.main()

def test_install_version_full_transaction_rollback_has_no_double_record_conflict():
    """R2-P1-1: Full installation rollback with record_object_diffs(root) must not raise TransactionConflict."""
    import types
    from jittor.compat.torch.installers.cuda.bindings import _install_version
    from jittor.compat.torch.context import ModuleRegistry
    from jittor.compat.transaction import InstallTransaction

    root = types.ModuleType("torch")
    registry = ModuleRegistry(root, modules={})
    # Pre-seed an existing root attribute and a reused child module owned by registry
    root.existing_marker = "keep"
    orig_ver = registry.ensure("torch.version")
    orig_ver.__version__ = "0.0.0"

    before_root = dict(vars(root))
    tx = InstallTransaction("full-install-sim")
    tx.acquire()
    try:
        _install_version(root, registry=registry)
        tx.record_object_diffs(root, before_root)
        # Simulate a downstream installer failing after _install_version
        tx.rollback()
    finally:
        tx.release()

    assert root.existing_marker == "keep"
    assert not hasattr(root, "__jittor_version__")
    assert not hasattr(root, "__torch_version__")
    assert not hasattr(root, "version")
    assert not hasattr(root, "__config__")
    assert orig_ver.__version__ == "0.0.0"
