"""Regression tests for Batch A Hub & Tooling PyTorch 2.11 contracts.

Covers #19367, #19366, #19365, #19364, #19360, #19359, #19346, #19342, #19341, #19340.
"""
import contextlib
import inspect
import io
import json
import os
import platform
import sys
import tempfile
import typing as T
import warnings
import zipfile

import pytest
from setuptools import Distribution

import jittor as jt
import torch
import torch.nn.functional as F
import torch.package as pkg
import torch.utils.benchmark as B
import torch.utils.cpp_extension as ce
import torch.utils.flop_counter as FC
from torch.utils.flop_counter import FlopCounterMode


# --- #19367: torch.utils.cpp_extension ---
def test_cpp_extension_paths_factories_and_with_options(tmp_path, monkeypatch):
    inc_sig = inspect.signature(ce.include_paths)
    lib_sig = inspect.signature(ce.library_paths)
    assert list(inc_sig.parameters) == ["device_type", "torch_include_dirs"]
    assert list(lib_sig.parameters) == ["device_type", "torch_include_dirs", "cross_target_platform"]
    assert ce.include_paths(torch_include_dirs=False) == []
    assert ce.library_paths(torch_include_dirs=False) == []
    assert len(ce.include_paths(device_type="cpu")) >= 1
    assert len(ce.library_paths(device_type="cpu")) >= 1
    with pytest.raises(TypeError):
        ce.include_paths(cuda=True)
    with pytest.raises(TypeError):
        ce.library_paths(cuda=True)

    ext = ce.CppExtension(
        "ext",
        ["a.cpp"],
        libraries=["m"],
        library_dirs=["/opt/x"],
        extra_objects=["foo.o"],
        depends=["h.h"],
        optional=True,
        runtime_library_dirs=["/opt/r"],
        py_limited_api=True,
        extra_compile_args=["-O2"],
    )
    assert ext.libraries == ["m", "c10", "torch", "torch_cpu"]
    assert "/opt/x" in ext.library_dirs and len(ext.library_dirs) >= 2
    assert len(ext.include_dirs) >= 1
    assert ext.extra_objects == ["foo.o"]
    assert ext.depends == ["h.h"]
    assert ext.optional is True
    assert ext.py_limited_api is True
    assert ext.runtime_library_dirs == ["/opt/r"]

    ext_def = ce.CppExtension("ext4", ["a.cpp"])
    assert ext_def.libraries == ["c10", "torch", "torch_cpu", "torch_python"]
    assert ext_def.extra_compile_args == []

    fake_cuda = str(tmp_path / "fake_cuda")
    monkeypatch.setenv("CUDA_HOME", fake_cuda)
    cext = ce.CUDAExtension("ext2", ["a.cu"], libraries=["custom"], define_macros=[("BAR", None)])
    assert cext.libraries == [
        "custom", "c10", "torch", "torch_cpu", "torch_python",
        "cudart", "c10_cuda", "torch_cuda",
    ]
    assert os.path.join(fake_cuda, "include") in cext.include_dirs
    assert os.path.join(fake_cuda, "lib64") in cext.library_dirs

    with pytest.raises(TypeError, match="must be an iterable of strings"):
        ce.CppExtension("ext_str", "a.cpp")

    opt_cls = ce.BuildExtension.with_options(use_ninja=False, verbose=True, bogus_option=7)
    assert opt_cls is not ce.BuildExtension
    cmd = opt_cls(Distribution())
    assert cmd.use_ninja is False
    assert bool(cmd.verbose) is True
    assert cmd.bogus_option == 7

    inline_dir = str(tmp_path / "no_create_on_bad_functions")
    with pytest.raises(ValueError, match="Expected 'functions' to be a list or dict"):
        ce.load_inline("inline_ext", "int f(){return 1;}", functions=123, build_directory=inline_dir)
    assert not os.path.exists(inline_dir)
    with pytest.raises(TypeError):
        ce.load_inline("inline_ext")
    with pytest.raises(TypeError):
        ce.load("ext_unknown_kw", ["a.cpp"], nonexistent_kwarg=True)


# --- #19366, #19365, #19364: torch.hub ---
def test_hub_cache_dir_and_preflight_xdg_fallback(tmp_path, monkeypatch):
    from jittor.compat.shim import preflight
    from jittor.compat.torch.installers import utilities as u

    monkeypatch.setattr(u, "_HUB_DIR_OVERRIDE", None)
    xdg = str(tmp_path / "xdg")
    th = str(tmp_path / "th")
    os.makedirs(xdg)
    os.makedirs(th)

    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", xdg)
    assert torch.hub._get_torch_home() == os.path.join(xdg, "torch")
    assert torch.hub.get_dir() == os.path.join(xdg, "torch", "hub")

    monkeypatch.setenv("TORCH_HOME", th)
    assert torch.hub._get_torch_home() == th
    assert torch.hub.get_dir() == os.path.join(th, "hub")

    # Verify preflight does not inject TORCH_HOME unless isolate_home is active
    env = {"HOME": str(tmp_path / "home"), "XDG_CACHE_HOME": xdg}
    os.makedirs(env["HOME"])
    preflight.prepare_import_environment(project_root=tmp_path, environ=env, force=True, configure_cuda=False)
    assert "TORCH_HOME" not in env


def test_hub_hash_verification_and_regex(tmp_path):
    match = torch.hub.HASH_REGEX.search("resnet18-bfd8deac.pth")
    assert match is not None and match.group(1) == "bfd8deac"
    assert torch.hub.HASH_REGEX.search("plain.pth") is None

    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"hello-torch-hub-payload")
    url = "file://" + str(payload)

    bad_dst = tmp_path / "bad.bin"
    with pytest.raises(RuntimeError, match='invalid hash value \\(expected "deadbeef"'):
        torch.hub.download_url_to_file(url, str(bad_dst), hash_prefix="deadbeef", progress=False)
    assert not bad_dst.exists()

    good_dst = tmp_path / "good.bin"
    torch.hub.download_url_to_file(url, str(good_dst), hash_prefix="896595ef", progress=False)
    assert good_dst.read_bytes() == b"hello-torch-hub-payload"

    empty_src = tmp_path / "empty.bin"
    empty_src.write_bytes(b"")
    empty_dst = tmp_path / "empty_out.bin"
    torch.hub.download_url_to_file("file://" + str(empty_src), str(empty_dst), progress=False)
    assert empty_dst.exists() and empty_dst.stat().st_size == 0

    ckpt = tmp_path / "model-0000000000000000.pth"
    torch.save({"w": torch.tensor([1.0, 2.0])}, str(ckpt))
    cache_dir = tmp_path / "cache"
    buf = io.StringIO()
    with pytest.raises(RuntimeError, match='invalid hash value \\(expected "0000000000000000"'):
        with contextlib.redirect_stdout(buf):
            torch.hub.load_state_dict_from_url(
                "file://" + str(ckpt), model_dir=str(cache_dir), check_hash=True, progress=False
            )
    assert "Downloading:" in buf.getvalue()
    assert not (cache_dir / "model-0000000000000000.pth").exists()


def test_hub_trust_repo_cached_and_interactive(tmp_path, monkeypatch):
    from jittor.compat.torch.installers import utilities as u

    work = tmp_path / "hub"
    repo_dir = work / "acme_demo_main"
    repo_dir.mkdir(parents=True)
    (repo_dir / "hubconf.py").write_text("def f():\n    return 41\n", encoding="utf-8")
    monkeypatch.setattr(u, "_HUB_DIR_OVERRIDE", str(work))

    def call_with_stdin(resp, trust):
        monkeypatch.setattr(sys, "stdin", io.StringIO(resp))
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            return torch.hub.load(
                "acme/demo:main", "f", skip_validation=True, verbose=False, trust_repo=trust
            )

    assert call_with_stdin("", "check") == 41
    assert call_with_stdin("", True) == 41
    assert (work / "trusted_list").read_text(encoding="utf-8").splitlines() == []
    assert call_with_stdin("y\n", False) == 41
    with pytest.raises(Exception, match="Untrusted repository."):
        call_with_stdin("n\n", False)
    with pytest.raises(ValueError, match="Unrecognized response maybe."):
        call_with_stdin("maybe\n", False)
    with pytest.raises(EOFError):
        call_with_stdin("", False)


# --- #19360: torch.jit.isinstance ---
def test_jit_isinstance_pep604_tuples_and_invalid_targets():
    J = torch.jit
    assert J.isinstance(3, int | str) is True
    assert J.isinstance(None, int | None) is True
    assert J.isinstance([1], list[int] | None) is True
    assert J.isinstance([1, "a"], T.List[int | str]) is True
    assert J.isinstance({"a": 1}, T.Dict[str, int | str]) is True
    assert J.isinstance([1], (T.List[int], str)) is True
    assert J.isinstance(1, (T.List[int], str)) is False
    assert J.isinstance({1}, T.Set[int]) is False
    assert J.isinstance([1], T.Sequence[int]) is False
    assert J.isinstance(len, T.Callable[[int], int]) is False
    assert J.isinstance(int, T.Type[int]) is False
    for bare in (T.List, list, T.Dict, dict, T.Tuple, tuple):
        with pytest.raises(RuntimeError, match="without .*contained type"):
            J.isinstance([1], bare)
    for bad_container in ([int], "abc"):
        with pytest.raises(RuntimeError, match="must be a type or a tuple of types"):
            J.isinstance(3, bad_container)
    with pytest.raises(TypeError):
        J.isinstance(3, T.Any)
    with pytest.raises(TypeError):
        J.isinstance((1, 2), T.Tuple[int, ...])


# --- #19359: torch.profiler.EventList.export_chrome_trace ---
def test_profiler_eventlist_export_chrome_trace_legacy_list(tmp_path):
    P = torch.profiler
    with P.profile(activities=[P.ProfilerActivity.CPU]) as prof:
        with P.record_function("work", args="alpha=7"):
            (torch.ones(4) + 1).sum().item()

    ev_path = str(tmp_path / "events.json")
    assert prof.events().export_chrome_trace(ev_path) is None
    with open(ev_path, encoding="utf-8") as fh:
        data = json.load(fh)
    assert isinstance(data, list)
    work = next(e for e in data if isinstance(e, dict) and e.get("name") == "work")
    assert sorted(work.keys()) == ["args", "dur", "name", "ph", "pid", "tid", "ts"]
    assert work["pid"] == "CPU functions"

    kineto_path = str(tmp_path / "kineto.json")
    assert prof.export_chrome_trace(kineto_path) is None
    with open(kineto_path, encoding="utf-8") as fh:
        kdata = json.load(fh)
    assert isinstance(kdata, dict) and "traceEvents" in kdata


# --- #19346: torch.package ---
def test_package_exporter_importer_contracts():
    buf = io.BytesIO()
    ex = pkg.PackageExporter(buf)
    assert (ex.get_unique_id(), ex.get_unique_id()) == ("0", "1")
    ex.save_binary("p", "x.bin", "hello")
    with pytest.raises(AssertionError, match="Tried to write file 'p/x.bin'"):
        ex.save_binary("p", "x.bin", b"dup")
    ex.close()
    with pytest.raises(AttributeError, match="zip_file"):
        ex.save_text("p", "after.txt", "a")

    buf.seek(0)
    imp = pkg.PackageImporter(buf)
    assert imp.load_binary("p", "x.bin") == b"hello"
    assert imp.python_version() == platform.python_version()
    imp.close()

    empty_ord = pkg.OrderedImporter()
    with pytest.raises(ModuleNotFoundError):
        empty_ord.import_module("math")
    bad_ord = pkg.OrderedImporter(123)
    with pytest.raises(TypeError, match="is not a Importer"):
        bad_ord.import_module("math")

    with pytest.raises(RuntimeError):
        pkg.PackageImporter(io.BytesIO(b"not a zip archive"))
    raw_zip = io.BytesIO()
    with zipfile.ZipFile(raw_zip, "w") as zf:
        zf.writestr("foo", "bar")
    raw_zip.seek(0)
    with pytest.raises(RuntimeError):
        pkg.PackageImporter(raw_zip)

    assert issubclass(pkg.EmptyMatchError, PackagingError := pkg.PackagingError) is False


# --- #19342 & #19341: torch.utils.benchmark ---
def test_benchmark_timer_measurement_taskspec_compare():
    m_torch = B.Timer("torch.zeros(1)", timer=lambda: 1.0).timeit(1)
    assert (m_torch.number_per_run, m_torch.raw_times) == (1, [1e-9])
    with pytest.raises(ValueError, match="global_setup is C\\+\\+ only"):
        B.Timer("x = 1", global_setup="y = 2")
    with pytest.raises(ValueError, match="Invalid language `java`"):
        B.Timer("pass", language="java")
    assert B.Timer("pass", timer=lambda: 1.0).timeit(0).number_per_run == 0
    assert B.Timer("pass", timer=lambda: 1.0).timeit(-3).number_per_run == -3
    with pytest.raises(TypeError):
        B.Timer("pass", timer=lambda: 1.0).timeit(5.0)
    with pytest.raises(TypeError):
        B.Timer("pass", timer=lambda: 1.0).timeit("5")
    m4 = B.Timer("pass", timer=lambda: 1.0).timeit(4)
    assert (m4.raw_times, m4.median) == ([1e-9], 2.5e-10)

    with pytest.raises(TypeError):
        B.TaskSpec("x")
    assert B.TaskSpec("x=1", "pass", label="lbl", sub_label="sub").title == "lbl: sub"
    assert B.TaskSpec("x=1", "pass", sub_label="sub").title == "x=1: sub"
    assert B.TaskSpec("x=1\ny=2", "pass").title == "stmt:\n  x=1\n  y=2"
    assert B.TaskSpec("x=1\ny=2", "pass", sub_label="sub").title == "stmt: (sub)\n  x=1\n  y=2"
    assert B.TaskSpec("", "pass").title == ""

    def mk(times, num=1, **kw):
        return B.Measurement(num, list(times), B.TaskSpec("x=1", "pass", **kw))

    assert round(mk([1.0, 2.0, 3.0, 4.0]).iqr, 6) == 1.5
    assert mk([1.0, 1.0, 1.0]).significant_figures == 4
    mb = mk([1.0, 1.1, 1.2, 1.3])
    assert (round(mb.iqr, 6), mb.has_warnings) == (0.15, True)
    assert mk([1.0]).meets_confidence() is True
    meta_m = mk([1.0], label="L", sub_label="S", env="E")
    assert (meta_m.title, meta_m.stmt, meta_m.as_row_name, meta_m.env) == ("L: S", "x=1", "S", "E")
    merged = B.Measurement.merge([mk([2.0, 4.0], num=2), mk([6.0], num=3)])
    assert [(m.times, m.number_per_run) for m in merged] == [([1.0, 2.0, 2.0], 1)]

    cmp_obj = B.Compare([mk([1.0], label="L", sub_label="a")])
    assert cmp_obj.colorize(rowwise=True) is None
    assert cmp_obj.trim_significant_figures() is None
    assert cmp_obj.highlight_warnings() is None
    assert cmp_obj.extend_results([mk([2.0], label="L", sub_label="b")]) is None
    with pytest.raises(ValueError, match="Expected an instance of `Measurement`"):
        B.Compare(["abc"])


# --- #19340: torch.utils.flop_counter ---
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_flop_counter_mode_ops_hierarchy_and_registry(device):
    if device == "cuda" and not jt.has_cuda:
        pytest.skip("CUDA not available")
    ctx = jt.flag_scope(use_cuda=1) if device == "cuda" else contextlib.nullcontext()
    with ctx:
        assert hasattr(FC, "register_flop_formula") and hasattr(FC, "flop_registry")
        assert len(FC.flop_registry) >= 5
        assert sorted(n for n in dir(FlopCounterMode) if not n.startswith("_")) == [
            "get_flop_counts", "get_table", "get_total_flops",
        ]

        a = torch.ones(3, 4, device=device)
        b = torch.ones(4, 5, device=device)
        with FlopCounterMode(display=False) as fc:
            _ = a @ b
        assert fc.get_total_flops() == 120
        assert {k: {str(op): v for op, v in d.items()} for k, d in fc.get_flop_counts().items()} == {
            "Global": {"aten.mm": 120},
        }

        ba = torch.ones(2, 3, 4, device=device)
        bb = torch.ones(2, 4, 5, device=device)
        with FlopCounterMode(display=False) as fc_bmm:
            _ = torch.bmm(ba, bb)
        assert fc_bmm.get_total_flops() == 240
        assert {k: {str(op): v for op, v in d.items()} for k, d in fc_bmm.get_flop_counts().items()} == {
            "Global": {"aten.bmm": 240},
        }

        with FlopCounterMode(display=False) as fc_conv:
            _ = F.conv2d(torch.ones(2, 3, 8, 8, device=device), torch.ones(6, 3, 3, 3, device=device))
        assert fc_conv.get_total_flops() == 23328
        assert "Global" in fc_conv.get_table()

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 5).to(device)

            def forward(self, x):
                return self.lin(x)

        tiny = Tiny()
        with FlopCounterMode(display=False) as fc_mod:
            y = tiny(torch.ones(3, 4, device=device, requires_grad=True))
            y.sum().backward()
        assert fc_mod.get_total_flops() == 360
        mod_counts = {k: {str(op): v for op, v in d.items()} for k, d in fc_mod.get_flop_counts().items()}
        assert mod_counts["Global"] == {"aten.addmm": 120, "aten.mm": 240}
        assert mod_counts["Tiny"] == {"aten.addmm": 120, "aten.mm": 240}
        assert mod_counts["Tiny.lin"] == {"aten.addmm": 120, "aten.mm": 240}

        with pytest.raises(ValueError, match="expected each target to be OpOverloadPacket"):
            FC.register_flop_formula(torch.ops.aten.mm.default)(lambda *args, **kw: 1)
        with pytest.raises(RuntimeError, match="duplicate registrations"):
            FC.register_flop_formula(torch.ops.aten.mm)(lambda *args, **kw: 1)
