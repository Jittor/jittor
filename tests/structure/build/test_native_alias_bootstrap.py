"""Native import aliases work without loading Jittor or its optional compat tree."""

from pathlib import Path
import sys

from _helpers.child_process import run_python_child


def test_native_import_and_math_do_not_load_optional_compat():
    script = r'''
import importlib.abc
import sys
class RejectCompat(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jittor.compat" or fullname.startswith("jittor.compat."):
            raise AssertionError("native startup imported " + fullname)
sys.meta_path.insert(0, RejectCompat())
import jittor as jt
x = jt.array([1., 2.])
assert jt.grad((x*x).sum(), x).numpy().tolist() == [2., 4.]
assert not any(name == "jittor.compat" or name.startswith("jittor.compat.") for name in sys.modules)
print("NATIVE_WITHOUT_COMPAT_OK")
'''
    result = run_python_child(["-c", script], without_torch_mode=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout
    assert "NATIVE_WITHOUT_COMPAT_OK" in result.stdout


def test_native_checkpoint_replay_does_not_import_torch_compat():
    script = r'''
import sys
import jittor as jt
from jittor.autograd.checkpoint import checkpoint

x = jt.array([1., 2.])
y = checkpoint(lambda t: t * t, x, preserve_rng_state=False)
assert jt.grad(y.sum(), x).numpy().tolist() == [2., 4.]
assert "jittor.compat.torch" not in sys.modules
'''
    result = run_python_child(["-c", script], without_torch_mode=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout


def test_requested_but_missing_compat_has_an_installation_error():
    script = r'''
import importlib.abc
import os
import sys
class MissingCompat(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jittor.compat":
            raise ModuleNotFoundError("optional package absent", name=fullname)
sys.meta_path.insert(0, MissingCompat())
os.environ["JITTOR_TORCH_SHIM"] = "1"
try:
    import jittor
except ModuleNotFoundError as error:
    assert "install the jittor-compat distribution" in str(error), error
else:
    raise AssertionError("missing requested compatibility was ignored")
print("MISSING_COMPAT_REPORTED")
'''
    result = run_python_child(["-c", script], without_torch_mode=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout
    assert "MISSING_COMPAT_REPORTED" in result.stdout


def test_legacy_alias_loads_its_optional_provider_on_demand():
    script = r'''
import sys
import jittor as jt
assert "jittor.compat" not in sys.modules
before = {kind: dict(vars(kind)) for kind in (jt.Var, jt.Module, jt.Function)}
import jittor.torch_compat
import torch
assert sys.modules["torch"] is torch and torch is not jt
assert torch._torch_compat_install_complete
assert torch.Tensor is not jt.Var and torch.nn.Module is not jt.Module
assert all(dict(vars(kind)) == attributes for kind, attributes in before.items())
assert "_torch_compat_install_context" not in vars(jt)
import jittor.torch_shim
import jittor.compat.shim
assert jittor.torch_shim is jittor.compat.shim
print("LEGACY_PROVIDER_OK")
'''
    result = run_python_child(["-c", script], without_torch_mode=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout
    assert "LEGACY_PROVIDER_OK" in result.stdout


def test_native_alias_loader_is_standalone_and_never_imports_compat():
    source = Path(__file__).resolve().parents[3] / "python/jittor/_runtime/import_aliases.py"
    script = r'''
import importlib
import importlib.abc
import importlib.util
import sys
import types

class RejectCompat(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jittor.compat" or fullname.startswith("jittor.compat."):
            raise AssertionError("native aliases imported optional compatibility: " + fullname)

sys.meta_path.insert(0, RejectCompat())
spec = importlib.util.spec_from_file_location("standalone_native_aliases", sys.argv[1])
aliases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aliases)
assert "jittor" not in sys.modules
assert not any(name == "jittor.compat" or name.startswith("jittor.compat.")
               for name in aliases.ALIASES.values())
root = types.ModuleType("jittor")
root.__path__ = []
sys.modules["jittor"] = root
legacy = "jittor.depthwise_conv"
canonical_name = aliases.ALIASES[legacy]
canonical = types.ModuleType(canonical_name)
sys.modules[canonical_name] = canonical
aliases.install_aliases(root)
assert aliases.import_alias(legacy) is canonical
assert importlib.import_module(legacy) is canonical
assert root.depthwise_conv is canonical
assert canonical.__name__ == canonical_name
assert not any(name == "jittor.compat" or name.startswith("jittor.compat.")
               for name in sys.modules)
print("native-alias-bootstrap-ok")
'''
    # `-I` already ignores PYTHONPATH -- the child puts `source` on its own
    # path from argv -- so the pin the helper adds is inert here. It still goes
    # through the helper: naming the interpreter directly is what the contract
    # in tests/structure/test_child_process_contract.py forbids, and an
    # exception that reads as an oversight cannot be told from one.
    result = run_python_child(["-I", "-c", script, str(source)],
                              text=True, merge_stderr=True, timeout=15)
    assert result.returncode == 0, result.stdout
    assert "native-alias-bootstrap-ok" in result.stdout
