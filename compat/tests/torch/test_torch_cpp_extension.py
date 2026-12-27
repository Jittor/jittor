"""Smoke tests for the Jittor-backed ``torch.utils.cpp_extension`` ABI shim.

3D Gaussian Splatting builds PyTorch-style C++/CUDA extensions
(``#include <torch/extension.h>``) for packages such as
diff-gaussian-rasterization, simple-knn, and fused-ssim. This test locks the
minimal contract those packages need: the deployed ``import torch`` shim exposes
``torch.utils.cpp_extension``, and a compiled pybind extension can receive/return
jittor Vars through ``torch::Tensor``.

Run:
    python -m pytest compat/tests/torch/test_torch_cpp_extension.py
"""
import os
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock
from _helpers import capability as _test_capability

import jittor as jt


class TestTorchCppExtensionArchFlags(unittest.TestCase):
    def test_reports_the_builder_cxx11_abi(self):
        import torch
        from jittor.compat.shim import cpp_extension

        expected = bool(cpp_extension.CXX11_ABI)
        self.assertEqual(torch.compiled_with_cxx11_abi(), expected)
        self.assertEqual(torch._C._GLIBCXX_USE_CXX11_ABI, expected)

    def test_setuptools_stamp_without_cuda_architecture(self):
        from pathlib import Path
        from jittor.compat.shim import NativeExtension, build, cpp_extension

        inputs = (SimpleNamespace(flags=SimpleNamespace(cuda_archs=[])),
                  SimpleNamespace(nvcc_flags=""))
        config = dict(cpp_extension.cfg(), arch_flags=None, _arch_inputs=inputs)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"JITTOR_TORCH_EXTENSIONS_DIR": tmp}), \
                mock.patch.object(cpp_extension, "_CFG", config), \
                mock.patch.object(build.subprocess, "run") as setup:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            root = Path(tmp) / "project"
            root.mkdir()
            script = root / "setup.py"
            src = root / "ext.cpp"
            script.touch()
            src.touch()
            ext = NativeExtension(str(root), setup_py=str(script), sources=(str(src),))
            output = root / "ext.so"
            setup.side_effect = lambda *args, **kwargs: output.touch()
            self.assertEqual(build.build_extension_dirs([ext]), [str(root)])
            self.assertEqual(build.build_extension_dirs([ext]), [])
            setup.assert_called_once()

            # A metadata probe must not supply empty flags to a later nvcc command.
            with self.assertRaisesRegex(RuntimeError, "cannot determine CUDA architecture"):
                cpp_extension._arch_flags(config)
            with mock.patch.dict(config, cc_path="another-compiler"):
                self.assertTrue(build._needs_build(ext))
            with mock.patch.dict(config, arch_flags=["-arch=compute_80"]):
                self.assertTrue(build._needs_build(ext))
            os.utime(src, (output.stat().st_mtime + 10,) * 2)
            self.assertTrue(build._needs_build(ext))

    def test_uses_detected_jittor_archs(self):
        from jittor.compat.shim.cpp_extension import _cuda_arch_flags

        fake_jittor = type("Jittor", (), {
            "flags": type("Flags", (), {"cuda_archs": [89, 80]})(),
        })()
        fake_compiler = type("Compiler", (), {"nvcc_flags": ""})()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            self.assertEqual(
                _cuda_arch_flags(fake_jittor, fake_compiler),
                ["-arch=compute_80", "-code=sm_80", "-code=sm_89"],
            )

    def test_honors_torch_cuda_arch_list(self):
        from jittor.compat.shim.cpp_extension import _cuda_arch_flags

        fake_jittor = type("Jittor", (), {
            "flags": type("Flags", (), {"cuda_archs": [89]})(),
        })()
        fake_compiler = type("Compiler", (), {"nvcc_flags": ""})()
        with mock.patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "8.0;8.6+PTX"}):
            self.assertEqual(
                _cuda_arch_flags(fake_jittor, fake_compiler),
                [
                    "-gencode=arch=compute_80,code=sm_80",
                    "-gencode=arch=compute_86,code=sm_86",
                    "-gencode=arch=compute_86,code=compute_86",
                ],
            )

    def test_expands_named_torch_cuda_arches(self):
        from jittor.compat.shim.cpp_extension import _torch_cuda_arch_flags

        self.assertEqual(
            _torch_cuda_arch_flags("Ampere;Ada;Hopper"),
            [
                "-gencode=arch=compute_80,code=sm_80",
                "-gencode=arch=compute_86,code=sm_86",
                "-gencode=arch=compute_86,code=compute_86",
                "-gencode=arch=compute_89,code=sm_89",
                "-gencode=arch=compute_89,code=compute_89",
                "-gencode=arch=compute_90,code=sm_90",
                "-gencode=arch=compute_90,code=compute_90",
            ],
        )

    def test_falls_back_to_compiler_arch_flags(self):
        from jittor.compat.shim.cpp_extension import _cuda_arch_flags

        fake_jittor = type("Jittor", (), {
            "flags": type("Flags", (), {"cuda_archs": []})(),
        })()
        fake_compiler = type("Compiler", (), {
            "nvcc_flags": "--fmad=false -arch=compute_75 -code=sm_75",
        })()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            self.assertEqual(
                _cuda_arch_flags(fake_jittor, fake_compiler),
                ["-arch=compute_75", "-code=sm_75"],
            )


class TestTorchCppExtensionImportIdentity(unittest.TestCase):
    def test_library_suffix_is_published(self):
        from torch.utils.cpp_extension import LIB_EXT

        self.assertEqual(LIB_EXT, ".pyd" if sys.platform == "win32" else ".so")

    def test_ninja_availability_probe_is_published(self):
        # DeepSpeed's op builders import this pair before their JIT load; the
        # missing names made even the optional CPU shm op fail at import.
        import torch
        backend = torch.utils.cpp_extension
        available = backend.is_ninja_available()
        self.assertIsInstance(available, bool)
        if available:
            self.assertIsNone(backend.verify_ninja_availability())

    def test_invalid_identity_fails_before_build(self):
        from jittor.compat.shim import cpp_extension
        from jittor.compat.shim.cpp_extension import torch_utils

        with mock.patch.object(cpp_extension, "build") as build:
            with self.assertRaisesRegex(ValueError, "must be a dotted"):
                torch_utils.load(
                    name="same_build_name",
                    sources=["unused.cpp"],
                    import_identity="invalid_identity",
                )
        build.assert_not_called()

    def test_distinct_identities_load_distinct_modules_with_same_build_name(self):
        from jittor.compat.shim.backends import flash_attention as flashattn_jittor
        from jittor.compat.shim import cpp_extension
        from jittor.compat.shim.cpp_extension import torch_utils

        build_name = "flash_attn_2_cuda_jittor"
        capabilities = (
            ("h32-fp16", "a1"),
            ("h32-h64-fp16", "b2"),
            ("h32-h64-fp16-bf16", "c3"),
        )
        imported_names = []
        created_modules = []

        class Loader:
            def exec_module(self, module):
                return None

        def fake_spec(name, path):
            imported_names.append(name)
            return SimpleNamespace(name=name, path=path, loader=Loader())

        def fake_module_from_spec(spec):
            module = ModuleType(spec.name)
            module.__file__ = spec.path
            created_modules.append(module)
            return module

        module_keys = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cpp_extension, "cfg", return_value={"ext_suffix": ".so"}), \
                mock.patch.object(cpp_extension, "build") as build, \
                mock.patch.object(torch_utils.importlib.util, "spec_from_file_location",
                                  side_effect=fake_spec), \
                mock.patch.object(torch_utils.importlib.util, "module_from_spec",
                                  side_effect=fake_module_from_spec):
            try:
                modules = []
                for generation, (capability, build_digest) in enumerate(
                        capabilities, start=1):
                    build_dir = os.path.join(tmp, build_digest)
                    identity = flashattn_jittor._official_import_identity(
                        capability, build_dir, build_name, generation=generation)
                    import_name = torch_utils._extension_import_name(
                        build_name, identity)
                    module_keys.append(import_name)
                    modules.append(torch_utils.load(
                        name=build_name,
                        sources=[os.path.join(tmp, "probe.cpp")],
                        build_directory=build_dir,
                        import_identity=identity,
                    ))
            finally:
                for key in module_keys:
                    sys.modules.pop(key, None)

        self.assertEqual(len({id(module) for module in modules}), 3)
        self.assertEqual(len({module.__file__ for module in modules}), 3)
        self.assertEqual(imported_names, module_keys)
        self.assertTrue(all(name.endswith("." + build_name)
                            for name in imported_names))
        self.assertEqual([call.kwargs["name"] for call in build.call_args_list],
                         [build_name] * 3)


def _torch_cpp_extension_available():
    try:
        import torch
        from torch.utils.cpp_extension import load_inline  # noqa: F401
        # This test is meaningful only when bare import torch is the deployed
        # jittor torch-shim, not a real PyTorch install.
        if not issubclass(torch.Tensor, jt.Var):
            return False
    except ImportError:
        return False
    return (_test_capability.check_accelerator("cuda", backend=jt).enabled
            and bool(jt.introspection.policy.startup.nvcc_path))


class TestTorchCppExtension(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not _torch_cpp_extension_available():
            raise unittest.SkipTest("needs deployed torch-shim + nvcc")

    def _build_probe_extension(self):
        import torch
        from torch.utils.cpp_extension import load_inline
        from jittor.compat.shim.cpp_extension import _find_pybind_include

        # ``torch/extension.h`` includes <pybind11/pybind11.h>, so building any
        # extension needs those headers. They are not part of jittor, and this
        # machine has no pybind11 at all -- report that rather than reporting a
        # compile failure whose cause is a missing build dependency.
        if _find_pybind_include() is None:
            self.skipTest("building a C++ extension needs the pybind11 headers; "
                          "they are not installed here")

        src = r"""
#include <torch/extension.h>

torch::Tensor identity(torch::Tensor x) {
    return x;
}

torch::Tensor row_at(torch::Tensor x, int64_t i) { return x[i]; }

std::vector<torch::Tensor> row_sorts(torch::Tensor x) {
    int64_t dim = -1;
    return {std::get<0>(torch::sort(x, true, -1)), std::get<1>(x.sort(true, dim)),
            x.argsort(true), torch::argsort(x, true, -1), at::argsort(x, true, dim, false),
            std::get<1>(torch::sort(x, -1)), std::get<1>(x.sort(dim, false)),
            x.argsort(-1), torch::argsort(x, dim, false), x.argsort(true, -1, false),
            std::get<1>(at::sort(x, true, dim, true)), x.argsort(-1, true)};
}

std::vector<torch::Tensor> ranges() {
    return {torch::arange(2.5), at::arange(0., 1., .25), torch::arange(1, 2.5),
            at::arange(1., 0, -.25, torch::kDouble), torch::arange(3)};
}

int64_t first_dim(torch::Tensor x) {
    return x.size(0);
}

bool is_cpu_tensor(torch::Tensor x) {
    return x.is_cpu();
}

bool empty_byte_data_ptr_is_null() {
    auto b = torch::empty(0, torch::kByte);
    return b.data_ptr<unsigned char>() == nullptr;
}

torch::Tensor resize_byte_buffer() {
    auto b = torch::empty(0, torch::kByte);
    b.resize_({16});
    TORCH_CHECK(b.data_ptr<unsigned char>() != nullptr, "resized byte buffer");
    return b;
}

torch::Tensor sort_values(torch::Tensor x) {
    auto r = torch::sort(x, 0, false);
    return std::get<0>(r);
}

torch::Tensor select_dim0(torch::Tensor x, torch::Tensor idx) {
    return torch::index_select(x, 0, idx);
}

torch::Tensor mask_ne(torch::Tensor x) {
    auto m = x != 2.0;
    return x.masked_select(m);
}

torch::Tensor view_as_bytes(torch::Tensor x) {
    return x.view(torch::kByte);
}

torch::Tensor zeros_like_with_options(torch::Tensor x) {
    return torch::zeros_like(x, x.options());
}

torch::Tensor sum_out_dim(torch::Tensor x, int64_t dim) {
    auto sizes = x.sizes().vec();
    int64_t d = dim < 0 ? dim + (int64_t)sizes.size() : dim;
    std::vector<int64_t> out_sizes;
    for (int64_t i = 0; i < (int64_t)sizes.size(); ++i)
        if (i != d) out_sizes.push_back(sizes[i]);
    auto out = torch::empty(out_sizes, x.options());
    at::sum_out(out, x, {dim});
    return out;
}

torch::Tensor sum_out_two_dims(torch::Tensor x, int64_t d0, int64_t d1) {
    auto sizes = x.sizes().vec();
    int64_t nd = (int64_t)sizes.size();
    int64_t a = d0 < 0 ? d0 + nd : d0;
    int64_t b = d1 < 0 ? d1 + nd : d1;
    std::vector<int64_t> out_sizes;
    for (int64_t i = 0; i < nd; ++i)
        if (i != a && i != b) out_sizes.push_back(sizes[i]);
    auto out = torch::empty(out_sizes, x.options());
    at::sum_out(out, x, {d0, d1});
    return out;
}

torch::Tensor zero_inplace(torch::Tensor x) {
    auto y = x.clone();
    y.zero_();
    return y;
}
"""
        build_dir = os.path.join(tempfile.gettempdir(), "jt_cpp_extension_test")
        mod = load_inline(
            name="jt_cpp_extension_test",
            cpp_sources=src,
            functions=[
                "identity", "first_dim", "is_cpu_tensor", "row_at", "row_sorts", "ranges",
                "empty_byte_data_ptr_is_null", "resize_byte_buffer",
                "sort_values", "select_dim0", "mask_ne", "view_as_bytes",
                "zeros_like_with_options",
                "sum_out_dim", "sum_out_two_dims", "zero_inplace",
            ],
            build_directory=build_dir,
            verbose=False,
        )
        return mod

    def test_sort_and_explicit_factories_under_cuda(self):
        import torch
        from torch.utils.cpp_extension import load_inline
        from jittor.compat.shim.cpp_extension import _find_pybind_include

        if _find_pybind_include() is None:
            self.skipTest("requires pybind11 headers")
        cpp = r"""
#include <torch/extension.h>
static_assert(FLT_MAX > 1 && INT_MAX > 1);
std::vector<torch::Tensor> device_results(int index);
std::vector<torch::Tensor> host_maps() {
    auto opt = torch::TensorOptions(torch::kInt32).device(torch::kCPU);
    auto vmap = torch::empty({3}, opt);
    TORCH_CHECK(vmap.is_cpu(), "expected host storage");
    int data[] = {2, 0, 1};
    std::copy(data, data + 3, vmap.data_ptr<int>());
    return {vmap, torch::tensor({2, 0, 1}, opt), torch::from_blob(data, {3}, opt),
            vmap.clone(), vmap.cuda().cpu(), vmap.cuda().to(torch::kCPU)};
}
"""
        cu = r"""
#include <torch/extension.h>
static_assert(FLT_MAX > 1 && INT_MAX > 1);
std::vector<torch::Tensor> device_results(int index) {
    auto opt = torch::TensorOptions(torch::kInt32).device(torch::kCUDA, index);
    auto x = torch::tensor({3, 1, 3, 1}, opt);
    auto sorted = torch::sort(x, true, 0, false);
    auto desc = at::sort(x, true, 0, true);
    auto scratch = torch::empty_like(x);
    scratch.resize_({2}).zero_();
    std::vector<torch::Tensor> results = {
        std::get<0>(sorted), std::get<1>(sorted), std::get<1>(desc),
        torch::argsort(x, true, 0, false), at::argsort(std::get<1>(sorted)),
        torch::zeros_like(x, x.options()), torch::ones({2}, opt),
        torch::full({2}, 7, opt), torch::arange(3, opt), scratch,
        x.cpu().to(torch::Device(torch::kCUDA, index)), x.clone(),
        torch::from_blob(x.data_ptr<int>(), {4}, torch::kInt32)
    };
    for (auto& t : results) {
        cudaPointerAttributes attr{};
        TORCH_CHECK(t.get_device() == index &&
                    cudaPointerGetAttributes(&attr, t.data_ptr()) == cudaSuccess &&
                    attr.type == cudaMemoryTypeDevice && attr.device == index,
                    "wrong CUDA allocation");
    }
    return results;
}
"""
        with jt.flag_scope(use_cuda=1), mock.patch.dict(os.environ, {
                "JITTOR_TORCH_EXT_HOST_ATEN": "0", "JITTOR_TORCH_EXT_NATIVE_ATEN": "1"}):
            mod = load_inline(
                name="jt_explicit_factory_probe", cpp_sources=cpp, cuda_sources=cu,
                functions=["host_maps", "device_results"],
                build_directory=os.path.join(tempfile.gettempdir(), "jt_explicit_factory_probe"))
            chart = torch.tensor([10, 20, 30], dtype=torch.int32, device="cpu")
            for vmap in mod.host_maps():
                vmap.sync()
                self.assertEqual((vmap.placement_backend, vmap.device_id), (0, -1))
                self.assertEqual(vmap.location(), "cpu")
                self.assertEqual(chart[vmap].tolist(), [30, 10, 20])
                self.assertEqual((chart + vmap).tolist(), [12, 20, 31])
            expected = [[1, 1, 3, 3], [1, 3, 0, 2], [0, 2, 1, 3],
                        [1, 3, 0, 2], [2, 0, 3, 1], [0] * 4, [1, 1], [7, 7],
                        [0, 1, 2], [0, 0]] + [[3, 1, 3, 1]] * 3
            original = jt.current_device()
            for index in range(jt.get_device_count()):
                results = mod.device_results(index)
                self.assertEqual(jt.current_device(), original)
                self.assertEqual(len(results), len(expected))
                for value, reference in zip(results, expected):
                    self.assertEqual((value.placement_backend, value.device_id), (1, index))
                    self.assertEqual(value.location(), "device")
                    self.assertEqual(value.tolist(), reference)

    def test_load_inline_tensor_roundtrip_and_cpu_residency(self):
        import torch

        mod = self._build_probe_extension()

        x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device="cpu")
        y = mod.identity(x)
        self.assertIsInstance(y, jt.Var)
        self.assertEqual(tuple(y.shape), (2, 2))
        self.assertAlmostEqual(float(y.sum().item()), 10.0)
        self.assertEqual(mod.first_dim(x), 2)
        self.assertTrue(mod.is_cpu_tensor(x))

    def test_cpu_strided_inputs_and_row_bounds(self):
        import torch

        mod = self._build_probe_extension()
        with jt.flag_scope(use_cuda=1):
            x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="cpu")
            for view, expected in ((x[:1].expand(4096, 2), [[1., 2.]] * 4096),
                                   (x.transpose(0, 1), [[1., 3., 5.], [2., 4., 6.]]),
                                   (x[1:, 1:], [[4.], [6.]])):
                result = mod.identity(view)
                self.assertEqual(result.sync().location(), "cpu")
                self.assertEqual(result.tolist(), expected)
            self.assertEqual(mod.row_at(x, -1).tolist(), [5., 6.])
            for value, index in ((x, -4), (x, 3), (x[:0], 0), (x.cuda(), 3)):
                with self.assertRaises(IndexError):
                    mod.row_at(value, index)

    def test_cpu_sort_overloads_and_ranges(self):
        import torch

        mod = self._build_probe_extension()
        for shape in ((2, 3), (1, 2, 3)):
            x = torch.tensor([[3, 1, 1], [4, 2, 5]], dtype=torch.int32, device="cpu").reshape(shape)
            results = mod.row_sorts(x)
            self.assertEqual(results[0].flatten().tolist(), [1, 1, 3, 2, 4, 5])
            for i, result in enumerate(results[1:], 1):
                self.assertEqual(tuple(result.shape), shape)
                self.assertEqual(result.flatten().tolist(),
                                 [0, 1, 2, 2, 0, 1] if i >= 10 else [1, 2, 0, 1, 0, 2])
        for value, dtype, expected in zip(mod.ranges(), [torch.float32] * 3 + [torch.float64, torch.int64],
                                          [[0., 1., 2.], [0., .25, .5, .75], [1., 2.],
                                           [1., .75, .5, .25], [0, 1, 2]]):
            self.assertEqual(value.dtype, dtype)
            self.assertEqual(value.tolist(), expected)

    def test_cuda_extension_preserves_setup_metadata(self):
        from torch.utils.cpp_extension import CUDAExtension

        ext = CUDAExtension(
            "pkg._C",
            ["rasterize_points.cu", "ext.cpp"],
            include_dirs=["third_party/glm"],
            define_macros=[("WITH_CUDA", None)],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--use_fast_math"]},
            extra_link_args=["-Wl,--as-needed"],
        )
        self.assertEqual(ext.name, "pkg._C")
        self.assertEqual(ext.include_dirs, ["third_party/glm"])
        self.assertEqual(ext.extra_link_args, ["-Wl,--as-needed"])
        self.assertEqual(ext.extra_compile_args["nvcc"], ["-O3", "--use_fast_math"])

    def test_import_jittor_as_torch_exposes_cpp_extension(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        self.assertTrue(hasattr(torch, "utils"))
        self.assertTrue(hasattr(torch.utils, "cpp_extension"))
        self.assertTrue(hasattr(torch.utils.cpp_extension, "CUDAExtension"))
        self.assertTrue(hasattr(torch.utils.cpp_extension, "load_inline"))
        y = checkpoint(lambda x: x * 2, torch.tensor([3.0]))
        self.assertEqual(float(y.item()), 6.0)

    def test_3dgs_style_tensor_ops(self):
        import torch

        mod = self._build_probe_extension()

        self.assertTrue(mod.empty_byte_data_ptr_is_null())
        byte_buf = mod.resize_byte_buffer()
        self.assertEqual(tuple(byte_buf.shape), (16,))
        self.assertEqual(byte_buf.dtype, torch.uint8)

        x = torch.tensor([3.0, 1.0, 2.0])
        idx = torch.tensor([2, 0], dtype=torch.int64)
        np = mod.sort_values(x).numpy()
        self.assertEqual(np.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(mod.select_dim0(x, idx).numpy().tolist(), [2.0, 3.0])
        self.assertEqual(mod.mask_ne(x).numpy().tolist(), [3.0, 1.0])

        b = mod.view_as_bytes(torch.tensor([1.0], dtype=torch.float32))
        self.assertEqual(tuple(b.shape), (4,))
        self.assertEqual(b.dtype, torch.uint8)

        z = mod.zeros_like_with_options(x)
        self.assertIsInstance(z, torch.Tensor)
        self.assertTrue(hasattr(z, "data_ptr"))
        self.assertNotEqual(z.data_ptr(), 0)
        self.assertEqual(tuple(z.shape), (3,))
        self.assertEqual(z.dtype, torch.float32)
        self.assertFalse(z.requires_grad)
        self.assertEqual(float(z.sum().item()), 0.0)
        z[:].copy_(torch.ones_like(z))
        self.assertEqual(float(z.sum().item()), 3.0)

    def test_sum_out_and_zero_inplace_cpu_and_cuda(self):
        import numpy as np
        import torch

        mod = self._build_probe_extension()
        rng = np.random.default_rng(19)
        arr = rng.normal(0.0, 0.5, (2, 4, 2, 7, 8)).astype("float32")

        # CPU float32: single dim (FlashAttention GQA layout) and non-contiguous dims
        x_cpu = torch.tensor(arr, device="cpu", dtype=torch.float32)
        np.testing.assert_allclose(
            mod.sum_out_dim(x_cpu, 3).numpy(), arr.sum(axis=3), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            mod.sum_out_two_dims(x_cpu, 0, 2).numpy(),
            arr.sum(axis=(0, 2)), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(
            mod.zero_inplace(x_cpu).numpy(), np.zeros_like(arr))

        # CUDA float32, float16, bfloat16 with zero backend fallbacks
        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            before = jt.core.backend_fallback_count()
            for dtype, atol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 3e-2)):
                with self.subTest(dtype=dtype):
                    x_gpu = torch.tensor(arr, device="cuda", dtype=dtype)
                    out1 = mod.sum_out_dim(x_gpu, 3)
                    self.assertEqual(out1.device.type, "cuda")
                    self.assertEqual(out1.dtype, dtype)
                    np.testing.assert_allclose(
                        out1.float().cpu().numpy(), arr.sum(axis=3),
                        rtol=atol, atol=atol)
                    out2 = mod.sum_out_two_dims(x_gpu, 0, 2)
                    self.assertEqual(out2.device.type, "cuda")
                    np.testing.assert_allclose(
                        out2.float().cpu().numpy(), arr.sum(axis=(0, 2)),
                        rtol=atol, atol=atol)
                    zeroed = mod.zero_inplace(x_gpu)
                    self.assertEqual(zeroed.device.type, "cuda")
                    np.testing.assert_array_equal(
                        zeroed.float().cpu().numpy(), np.zeros_like(arr))
            self.assertEqual(jt.core.backend_fallback_count(), before)


class TestShimHeadersInvalidateTheBuildCache(unittest.TestCase):
    """A shim header edit has to recompile, not report "up-to-date".

    The up-to-date checks compare an object's source mtime and its compile
    command, so they never saw a header change. Editing ``torch/extension.h``
    therefore reused objects compiled against the old text: the extension kept a
    call to a symbol the new header no longer defined, every object was reported
    "up-to-date", and the failure only appeared later as ``undefined symbol`` at
    import. The shim's header content is carried in the command as
    ``-DJTORCH_SHIM_ABI=<digest>`` so that cannot happen silently again.
    """

    # build() only needs these keys for a single C++ source; the compiler itself
    # is faked below, so the paths do not have to exist.
    _CFG = {
        "cc_path": "/bin/true", "nvcc_path": "/bin/true", "ext_suffix": ".so",
        "src_inc": "", "extern_inc": "", "extern_cuda_inc": "",
        # Every other include is an empty placeholder because the compiler is
        # faked and the values never reach one. `pybind_inc` is not: a build
        # without pybind11 headers cannot succeed, so `_common_includes`
        # refuses instead of emitting a command g++ would reject later.
        "py_inc": "", "pybind_inc": "/stub/pybind11/include",
        "cuda_includes": [],
        "core_dirs": [], "arch_flags": [], "cores": {}, "cuda_libs": [],
        # The real cfg() always carries these two (None when there is no CUDA
        # runtime / no wheel stack); the build path reads them unconditionally.
        "cudart_lib": None, "cuda_wheel_fingerprint": None,
    }

    @staticmethod
    def _abi_digest_in(commands):
        for cmd in commands:
            for arg in cmd:
                if arg.startswith("-DJTORCH_SHIM_ABI="):
                    return arg.split("=", 1)[1]
        return None

    def test_editing_a_shim_header_recompiles(self):
        from jittor.compat.shim import cpp_extension

        with tempfile.TemporaryDirectory() as tmp:
            include = os.path.join(tmp, "include")
            os.makedirs(os.path.join(include, "torch"))
            header = os.path.join(include, "torch", "extension.h")
            build_dir = os.path.join(tmp, "build")
            os.makedirs(build_dir)
            src = os.path.join(tmp, "probe.cpp")
            commands = []

            def write(path, text):
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(text)

            def fake_run(cmd, **kwargs):
                commands.append(list(cmd))
                # The compiler is faked, so create the object it was asked for --
                # otherwise _object_matches_command sees a missing object and the
                # "unchanged tree" case would compile for the wrong reason.
                if "-o" in cmd:
                    write(cmd[cmd.index("-o") + 1], "")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            write(header, "// v1\n")
            write(src, "int probe() { return 0; }\n")

            with mock.patch.object(cpp_extension, "SHIM_INCLUDE", include), \
                    mock.patch.object(cpp_extension, "SHIM_SOURCES", []), \
                    mock.patch.object(cpp_extension, "cfg",
                                      return_value=dict(self._CFG)), \
                    mock.patch.object(cpp_extension.subprocess, "run",
                                      side_effect=fake_run):
                cpp_extension.build("probe", [src], build_dir, verbose=False)
                self.assertEqual(len(commands), 2,
                                 "expected one compile and one link, got %r" % commands)
                first = self._abi_digest_in(commands)
                self.assertIsNotNone(
                    first, "the shim header digest never reached the compiler")

                commands.clear()
                cpp_extension.build("probe", [src], build_dir, verbose=False)
                self.assertEqual(commands, [],
                                 "an unchanged tree recompiled: %r" % commands)

                commands.clear()
                write(header, "// v2: the ABI changed\n")
                cpp_extension.build("probe", [src], build_dir, verbose=False)
                self.assertNotEqual(commands, [],
                                    "a shim header edit was ignored by the cache")
                self.assertNotEqual(first, self._abi_digest_in(commands))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestMissingPybind11IsNamed(unittest.TestCase):
    """A missing prerequisite has to name itself.

    ``include/torch/extension.h`` includes <pybind11/pybind11.h> and
    <pybind11/stl.h> unconditionally, so an extension cannot build without the
    headers. Before this, ``_common_includes`` simply dropped the ``-I`` and
    let g++ fail, and the flash-attention bridge reported the result as
    ``import flash_attn_jittor_cuda failed: No module named
    'flash_attn_jittor_cuda'`` -- a symptom that sends the reader looking for a
    missing Python module rather than a missing header.
    """

    def _config(self, pybind_inc):
        return {
            "pybind_inc": pybind_inc,
            "src_inc": "/src", "extern_inc": "/extern",
            "extern_cuda_inc": "/extern/cuda", "py_inc": "/py",
            "cuda_includes": (), "core_dirs": (),
        }

    def test_the_error_names_pybind11_and_how_to_supply_it(self):
        from jittor.compat.shim.cpp_extension import _common_includes
        with self.assertRaises(RuntimeError) as caught:
            _common_includes(self._config(None), [])
        message = str(caught.exception)
        self.assertIn("pybind11", message)
        self.assertIn("PYTHONPATH", message)

    def test_a_found_include_still_reaches_the_command_line(self):
        # The guard must not cost the ordinary path its include.
        from jittor.compat.shim.cpp_extension import _common_includes
        flags = _common_includes(self._config("/somewhere/pybind11/include"), [])
        self.assertIn("-I/somewhere/pybind11/include", flags)


class TestCoreHeadersAreOnTheIncludePath(unittest.TestCase):
    """`src_inc` has to find `core/common.h` in a checkout, not just a wheel.

    4.15 moved the C++ core out of the Python package to the repo top level.
    The config used to join `jittor_path/src`, which is the installed-wheel
    layout; from a checkout it named a directory that does not exist, so every
    extension failed on `#include "core/common.h"`. The flash-attention bridge
    reported that as `No module named 'flash_attn_jittor_cuda'`, so the cause
    never reached the caller. `core_root()` exists for exactly this and names
    `core/common.h` as its marker.
    """

    def test_src_inc_contains_the_marker_header(self):
        import os
        from jittor.compat.shim.cpp_extension import cfg
        src_inc = cfg()["src_inc"]
        self.assertTrue(
            os.path.isfile(os.path.join(src_inc, "core", "common.h")),
            "src_inc=%r has no core/common.h, so every extension built "
            "through the shim will fail to compile" % (src_inc,))


class TestParallelAndSharedObjectBuild(unittest.TestCase):
    def test_build_extension_inherits_host_assertion_mode_and_allows_overrides(self):
        from setuptools import Distribution
        from jittor.compat.shim import cpp_extension
        from jittor.compat.shim.cpp_extension import torch_utils

        flags = {"cxx": ["-UNDEBUG"], "nvcc": ["-lineinfo"]}
        ext = torch_utils.CUDAExtension("probe", ["unit.cpp", "kernel.cu"],
                                        extra_compile_args=flags)
        command = torch_utils.BuildExtension(Distribution())
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(command, "get_ext_fullpath", return_value=os.path.join(tmp, "probe.so")), \
                mock.patch.object(torch_utils, "_external_build_dir", return_value=tmp), \
                mock.patch.object(cpp_extension, "build") as build:
            for debug, cflags, expected in (
                    (False, "-DNDEBUG -O2", ["-DNDEBUG", "-UNDEBUG"]),
                    (True, "-DNDEBUG -O2", ["-UNDEBUG"]),
                    (False, "-O2", ["-UNDEBUG"])):
                command.debug = debug
                with mock.patch("sysconfig.get_config_var", return_value=cflags):
                    command.build_extension(ext)
                self.assertEqual(build.call_args.kwargs["extra_cflags"], expected)
                self.assertEqual(build.call_args.kwargs["extra_cuda_cflags"], ["-lineinfo"])
                self.assertEqual(flags["cxx"], ["-UNDEBUG"])

    def test_load_and_load_inline_inherit_host_assertion_mode_and_allow_overrides(self):
        from jittor.compat.shim import cpp_extension
        from jittor.compat.shim.cpp_extension import torch_utils

        caller_flags = ["-UNDEBUG"]
        fake_mod = ModuleType("probe_load")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cpp_extension, "build") as build, \
                mock.patch("importlib.util.spec_from_file_location") as spec_fn, \
                mock.patch("importlib.util.module_from_spec", return_value=fake_mod):
            spec_fn.return_value.loader.exec_module = lambda mod: None
            for idx, (cflags, expected) in enumerate((
                    ("-DNDEBUG -O2", ["-DNDEBUG", "-UNDEBUG"]),
                    ("-O2", ["-UNDEBUG"]))):
                with mock.patch("sysconfig.get_config_var", return_value=cflags):
                    torch_utils.load(
                        "probe_load",
                        ["unit.cpp"],
                        extra_cflags=caller_flags,
                        build_directory=tmp,
                        force=True,
                        import_identity=f"_jt_ndebug_probe_{idx}.probe_load",
                    )
                    torch_utils.load_inline(
                        "probe_inline",
                        cpp_sources="int probe() { return 0; }",
                        extra_cflags=caller_flags,
                        build_directory=os.path.join(tmp, f"inline_{idx}"),
                        force=True,
                        import_identity=f"_jt_ndebug_inline_mock_{idx}.probe_inline",
                    )
                self.assertEqual(build.call_args_list[-2].kwargs["extra_cflags"], expected)
                self.assertEqual(build.call_args_list[-1].kwargs["extra_cflags"], expected)
                self.assertEqual(caller_flags, ["-UNDEBUG"])

        if not jt.introspection.policy.startup.nvcc_path:
            return

        def _probe_src(mod_name):
            return f"""
#include <Python.h>
static struct PyModuleDef kMod = {{PyModuleDef_HEAD_INIT, "{mod_name}", nullptr, -1, nullptr}};
PyMODINIT_FUNC PyInit_{mod_name}(void) {{
    PyObject* m = PyModule_Create(&kMod);
#ifdef NDEBUG
    PyModule_AddIntConstant(m, "NDEBUG_ACTIVE", 1);
#else
    PyModule_AddIntConstant(m, "NDEBUG_ACTIVE", 0);
#endif
    return m;
}}
"""

        import shutil
        import sysconfig
        py_inc = cpp_extension._find_pybind_include() or sysconfig.get_path("include")
        tmp = tempfile.mkdtemp()
        try:
            with mock.patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "8.9"}, clear=False), \
                    mock.patch.object(cpp_extension, "SHIM_SOURCES", []), \
                    mock.patch.object(cpp_extension, "_find_pybind_include", return_value=py_inc), \
                    mock.patch("sysconfig.get_config_var", return_value="-DNDEBUG -O2"):
                cpp_extension._CFG = None
                try:
                    rel_mod = torch_utils.load_inline(
                        "ndebug_rel_probe",
                        cpp_sources=_probe_src("ndebug_rel_probe"),
                        build_directory=os.path.join(tmp, "rel"),
                        import_identity="_jt_ndebug_inline_rel.ndebug_rel_probe",
                    )
                    dbg_mod = torch_utils.load_inline(
                        "ndebug_dbg_probe",
                        cpp_sources=_probe_src("ndebug_dbg_probe"),
                        extra_cflags=["-UNDEBUG"],
                        build_directory=os.path.join(tmp, "dbg"),
                        import_identity="_jt_ndebug_inline_dbg.ndebug_dbg_probe",
                    )
                finally:
                    cpp_extension._CFG = None
                self.assertEqual(rel_mod.NDEBUG_ACTIVE, 1)
                self.assertEqual(dbg_mod.NDEBUG_ACTIVE, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cancelled_unit_does_not_mask_compile_error(self):
        from concurrent.futures import Future
        from jittor.compat.shim import cpp_extension as builder

        failed, queued = Future(), Future()
        error = RuntimeError("compile failed: atlas.cpp")
        failed.set_exception(error)
        # Deliver the failure first, while the other unit is still cancellable.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(builder, "SHIM_SOURCES", []), \
                mock.patch.object(builder, "_compile_jobs", return_value=2), \
                mock.patch.object(builder, "_common_includes", return_value=[]), \
                mock.patch.object(builder, "ThreadPoolExecutor") as pool, \
                mock.patch.object(builder, "as_completed", side_effect=iter):
            pool.return_value.__enter__.return_value.submit.side_effect = [failed, queued]
            with self.assertRaises(RuntimeError) as caught:
                builder.build("failure_probe", ["atlas.cpp", "other.cpp"], tmp, force=True)
        self.assertTrue(queued.cancelled())
        self.assertIs(caught.exception, error)

    def test_compile_jobs_honors_env_overrides(self):
        from jittor.compat.shim import cpp_extension

        with mock.patch.dict(os.environ, {"MAX_JOBS": "4"}, clear=False):
            os.environ.pop("JITTOR_CPP_EXTENSION_JOBS", None)
            self.assertEqual(cpp_extension._compile_jobs(10), 4)
            self.assertEqual(cpp_extension._compile_jobs(2), 2)
        with mock.patch.dict(
            os.environ,
            {"MAX_JOBS": "4", "JITTOR_CPP_EXTENSION_JOBS": "6"},
            clear=False,
        ):
            self.assertEqual(cpp_extension._compile_jobs(10), 6)

    def test_parallel_build_and_path_independent_object_cache(self):
        import threading
        from jittor.compat.shim import cpp_extension

        with tempfile.TemporaryDirectory() as tmp:
            root_a = os.path.join(tmp, "checkout_a")
            root_b = os.path.join(tmp, "checkout_b")
            obj_cache = os.path.join(tmp, "obj_cache")
            build_dir = os.path.join(tmp, "build_dir")
            os.makedirs(root_a)
            os.makedirs(root_b)
            srcs_a = []
            srcs_b = []
            for idx in range(4):
                rel = f"unit_{idx}.cpp"
                for root, out_list in ((root_a, srcs_a), (root_b, srcs_b)):
                    path = os.path.join(root, rel)
                    with open(path, "w", encoding="utf-8") as handle:
                        handle.write(f"int f_{idx}() {{ return {idx}; }}\n")
                    out_list.append(path)

            fake_cfg = {
                "cc_path": "/usr/bin/g++",
                "nvcc_path": "/usr/bin/nvcc",
                "ext_suffix": ".so",
                "pybind_inc": "/pybind/include",
                "src_inc": "/src",
                "extern_inc": "/extern",
                "extern_cuda_inc": "/extern/cuda",
                "py_inc": "/py",
                "cuda_includes": ("/cuda/include",),
                "cuda_libs": ("/cuda/lib64",),
                "cudart_lib": None,
                "cuda_wheel_fingerprint": None,
                "cores": {},
                "core_dirs": (),
                "arch_flags": ["-arch=compute_89", "-code=sm_89"],
            }

            active = 0
            max_active = 0
            compile_calls = []
            link_calls = []
            lock = threading.Lock()
            barrier = threading.Barrier(2)

            def fake_run(cmd, capture_output=True, text=True):
                nonlocal active, max_active
                if "-shared" in cmd:
                    out_idx = cmd.index("-o") + 1
                    with open(cmd[out_idx], "wb") as handle:
                        handle.write(b"SO")
                    link_calls.append(cmd)
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                    compile_calls.append(cmd[2])
                try:
                    try:
                        barrier.wait(timeout=2.0)
                    except threading.BrokenBarrierError:
                        pass
                    out_idx = cmd.index("-o") + 1
                    with open(cmd[out_idx], "wb") as handle:
                        handle.write(b"OBJ")
                finally:
                    with lock:
                        active -= 1
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {"JITTOR_CPP_EXTENSION_JOBS": "4"}, clear=False), \
                    mock.patch.object(cpp_extension, "cfg", return_value=fake_cfg), \
                    mock.patch.object(cpp_extension, "SHIM_SOURCES", []), \
                    mock.patch.object(cpp_extension, "_metadata_root", return_value=os.path.join(tmp, "meta")), \
                    mock.patch.object(cpp_extension, "toolchain_signature", return_value={"v": 1}), \
                    mock.patch.object(cpp_extension.subprocess, "run", side_effect=fake_run):
                out1 = cpp_extension.build(
                    name="demo_ext",
                    sources=srcs_a,
                    build_dir=build_dir,
                    include_dirs=[root_a],
                    verbose=False,
                    object_cache_dir=obj_cache,
                    cache_path_aliases=((root_a, "<SRC>"),),
                )
                self.assertEqual(len(compile_calls), 4)
                self.assertEqual(len(link_calls), 1)
                self.assertGreaterEqual(max_active, 2)

                # Moving the identical checkout from root_a to root_b must reuse
                # all cached .o files AND the linked .so without recompiling.
                out2 = cpp_extension.build(
                    name="demo_ext",
                    sources=srcs_b,
                    build_dir=build_dir,
                    include_dirs=[root_b],
                    verbose=False,
                    object_cache_dir=obj_cache,
                    cache_path_aliases=((root_b, "<SRC>"),),
                )
                self.assertEqual(out1, out2)
                self.assertEqual(len(compile_calls), 4)
                self.assertEqual(len(link_calls), 1)
