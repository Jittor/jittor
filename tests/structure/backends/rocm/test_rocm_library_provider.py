"""ROCm provider build/layout contracts without Jittor or HIP initialization."""

import importlib
import importlib.util
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[4]
ROCM = ROOT / "backends" / "rocm"


def load_build():
    spec = importlib.util.spec_from_file_location("rocm_library_build_test", ROCM / "build.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def sdk_fixture(tmp_path):
    sdk = tmp_path / "ROCm SDK"
    for header in ("hipblas/hipblas.h", "rocprim/device/device_scan.hpp", "hiprand/hiprand_kernel.h"):
        path = sdk / "include" / header
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (sdk / "lib64").mkdir()
    (sdk / "lib64" / "libhipblas.so").touch()
    return sdk


@pytest.mark.parametrize("parent_name", ["source", "cuda-workspace"])
def test_specs_resolve_only_native_source_and_quote_paths(tmp_path, parent_name):
    build = load_build()
    sdk = sdk_fixture(tmp_path)
    rocm_root = tmp_path / parent_name / "rocm"
    shutil.copytree(ROCM / "libraries", rocm_root / "libraries")
    blas = build.library_build(sdk, rocm_root, "hipblas")
    scan = build.library_build(sdk, rocm_root, "rocprim")
    rng = build.library_build(sdk, rocm_root, "hiprand")
    assert blas.libraries == ("hipblas",)
    assert blas.library_dirs == (str(sdk / "lib64"),)
    assert scan.libraries == scan.library_dirs == ()
    assert rng.libraries == rng.library_dirs == ()
    assert "-I" + str(sdk / "include") in shlex.split(blas.extra_flags)
    assert "-Wl,-rpath," + str(sdk / "lib64") in shlex.split(blas.extra_flags)
    for spec in (blas, scan, rng):
        assert spec.sources
        assert all(Path(path).is_file() for path in spec.sources)
        assert all(rocm_root / "libraries" in Path(path).parents for path in spec.sources)
        # Backend ownership is relative to its source root, not the checkout
        # parent (which can legitimately be named cuda-workspace).
        assert all("cuda" not in Path(path).relative_to(rocm_root).as_posix()
                   for path in spec.sources)
    assert any(path.endswith("scan.cu") for path in scan.sources)
    assert any(path.endswith("rocprim_argsort_op.cc") for path in scan.sources)
    assert any(path.endswith("argsort.cu") for path in scan.sources)
    assert any(path.endswith("random.cu") for path in rng.sources)
    assert any(path.endswith("hipblas_sdpa_math_op.cc") for path in blas.sources)
    assert any(path.endswith("sdpa_math.cu") for path in blas.sources)
    assert any(path.endswith("hipblas_triton_causal_op.cc") for path in blas.sources)
    assert any(path.endswith("hipblas_triton_causal_op.h") for path in blas.sources)
    with pytest.raises(AttributeError):
        blas.name = "cublas"


def test_rocsolver_requires_both_sdk_owners(tmp_path):
    sdk = sdk_fixture(tmp_path)
    build = load_build()
    for name in ('rocsolver', 'rocblas'):
        (sdk / ('include/' + name)).mkdir()
        (sdk / ('include/' + name + '/' + name + '.h')).touch()
    (sdk / 'lib64/librocsolver.so').touch()
    incomplete = build.library_build(sdk, ROCM, 'hipblas')
    assert not any('rocsolver' in path for path in incomplete.sources)
    (sdk / 'lib64/librocblas.so').touch()
    enabled = build.library_build(sdk, ROCM, 'hipblas')
    assert 'rocsolver' in enabled.libraries and 'rocblas' in enabled.libraries
    for op in ('solve', 'svd'):
        assert any(path.endswith('rocsolver/rocsolver_' + op + '_op.cc') for path in enabled.sources)


def test_hipfft_requires_complete_sdk(tmp_path):
    build = load_build()
    sdk = sdk_fixture(tmp_path)
    assert build.library_build(sdk, ROCM, "hipfft", optional=True) is None
    header = sdk / "include/hipfft/hipfft.h"
    header.parent.mkdir()
    header.touch()
    assert build.library_build(sdk, ROCM, "hipfft", optional=True) is None
    (sdk / "lib64/libhipfft.so").touch()
    spec = build.library_build(sdk, ROCM, "hipfft", optional=True)
    assert spec.libraries == ("hipfft",)
    assert any(path.endswith("hipfft_real_op.cc") for path in spec.sources)


def test_optional_miopen_requires_header_and_library(tmp_path):
    build = load_build()
    sdk = sdk_fixture(tmp_path)
    header = sdk / "include/miopen/miopen.h"
    header.parent.mkdir()
    header.touch()
    missing_library = build.library_build(sdk, ROCM, "hipblas")
    assert missing_library.libraries == ("hipblas",)
    assert "HAS_ROCM_MIOPEN" not in missing_library.defines
    (sdk / "lib64/libMIOpen.so").touch()
    enabled = build.library_build(sdk, ROCM, "hipblas")
    assert enabled.libraries == ("hipblas", "MIOpen")
    assert "-DHAS_ROCM_MIOPEN" in shlex.split(enabled.extra_flags)
    assert "-lMIOpen" in shlex.split(enabled.extra_flags)
    assert any(path.endswith("miopen/miopen_conv.cc") for path in enabled.sources)
    assert any(path.endswith("miopen/miopen_conv2d_op.cc") for path in enabled.sources)
    assert any(path.endswith("miopen/miopen_conv_transpose2d_op.cc") for path in enabled.sources)
    assert not any(path.endswith("miopen_conv_transpose2d_op.cc") for path in missing_library.sources)
    assert any(path.endswith("miopen/miopen_rnn_inference_op.cc") for path in enabled.sources)
    assert not any(path.endswith("miopen_rnn_inference_op.cc") for path in missing_library.sources)
    header.unlink()
    missing_header = build.library_build(sdk, ROCM, "hipblas")
    assert missing_header.libraries == ("hipblas",)
    assert "HAS_ROCM_MIOPEN" not in missing_header.defines


def test_optional_hipblaslt_requires_header_and_library(tmp_path):
    build = load_build()
    sdk = sdk_fixture(tmp_path)
    header = sdk / "include/hipblaslt/hipblaslt.h"
    header.parent.mkdir(parents=True)
    header.touch()
    disabled = build.library_build(sdk, ROCM, "hipblas")
    assert "hipblaslt" not in disabled.libraries
    assert "HAS_ROCM_HIPBLASLT" not in disabled.defines
    assert any(path.endswith("/linear_bias.cu") for path in disabled.sources)
    assert not any(path.endswith("hipblaslt_gemm.cc") for path in disabled.sources)
    (sdk / "lib64/libhipblaslt.so").touch()
    enabled = build.library_build(sdk, ROCM, "hipblas")
    assert "hipblaslt" in enabled.libraries
    assert "HAS_ROCM_HIPBLASLT" in enabled.defines
    assert any(path.endswith("hipblaslt_gemm.cc") for path in enabled.sources)
    assert any(path.endswith("hipblas_linear_bias_op.cc") for path in enabled.sources)


def test_missing_sdk_and_unknown_provider_fail_before_build(tmp_path):
    build = load_build()
    with pytest.raises(RuntimeError, match="development header"):
        build.library_build(tmp_path, ROCM, "hipblas")
    sdk = sdk_fixture(tmp_path)
    (sdk / "lib64" / "libhipblas.so").unlink()
    with pytest.raises(RuntimeError, match="libhipblas.so"):
        build.library_build(sdk, ROCM, "hipblas")
    for name in ("MIOpen", "rccl", "cublas", "cub"):
        with pytest.raises(NotImplementedError, match="no native ROCm library provider"):
            build.library_build(sdk, ROCM, name)


def load_installer(monkeypatch):
    package = ModuleType("rocm_provider_test")
    package.__path__ = [str(ROCM)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, package.__name__ + ".build", load_build())
    spec = importlib.util.spec_from_file_location(
        package.__name__ + ".libraries.install", ROCM / "libraries" / "install.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_install_publishes_real_providers_only_after_all_compile(tmp_path, monkeypatch):
    installer = load_installer(monkeypatch)
    sdk = sdk_fixture(tmp_path)
    calls, published = [], []

    def compile_ops(sources, **kwargs):
        assert not published
        assert kwargs["backend"] == "accelerator"
        assert kwargs["return_module"] is True
        calls.append((sources, kwargs))
        return object()

    context = SimpleNamespace(
        config=SimpleNamespace(resources={"rocm_home": str(sdk)}),
        compile_custom_ops=compile_ops,
        publish_library=lambda name, module: published.append((name, module)))
    result = installer.install_libraries(context)
    assert len(calls) == 3
    assert tuple(published) == result
    assert [name for name, _ in published] == ["hipblas", "rocprim", "hiprand"]


def test_provider_hooks_reach_the_native_library_installer(tmp_path, monkeypatch):
    name = "rocm_provider_hooks_test"
    spec = importlib.util.spec_from_file_location(name, ROCM / "__init__.py")
    provider = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, provider)
    spec.loader.exec_module(provider)
    sdk = sdk_fixture(tmp_path)
    published = []
    context = SimpleNamespace(
        config=SimpleNamespace(resources={"rocm_home": str(sdk)}),
        compile_custom_ops=lambda *args, **kwargs: object(),
        publish_library=lambda name, module: published.append(name))
    assert provider.install_extern(context) is True
    assert published == ["hipblas", "rocprim", "hiprand"]
    installer = importlib.import_module(name + ".libraries.install")
    calls = []
    monkeypatch.setattr(installer, "install_kernels", lambda: calls.append("registered"))
    kernels = ModuleType(name + ".kernels")
    kernels.install_kernels = lambda: calls.append("native")
    monkeypatch.setitem(sys.modules, kernels.__name__, kernels)
    optim = ModuleType(name + ".kernels.optim")
    optim.install_kernels = lambda: calls.append("optim")
    monkeypatch.setitem(sys.modules, optim.__name__, optim)
    provider.post_process(context)
    assert calls == ["registered", "native", "optim"]


def test_compilation_failure_is_not_published_or_swallowed(tmp_path, monkeypatch):
    installer = load_installer(monkeypatch)
    sdk = sdk_fixture(tmp_path)
    calls, published = [], []

    def compile_ops(sources, **kwargs):
        calls.append(sources)
        if len(calls) == 3:
            raise RuntimeError("HIP compiler failure")
        return object()

    context = SimpleNamespace(
        config=SimpleNamespace(resources={"rocm_home": str(sdk)}),
        compile_custom_ops=compile_ops,
        publish_library=lambda *args: published.append(args))
    with pytest.raises(RuntimeError, match="HIP compiler failure"):
        installer.install_libraries(context)
    assert not published


def test_python_registration_is_narrow_and_uses_native_names(monkeypatch):
    installer = load_installer(monkeypatch)
    calls = []
    rules = []
    dispatch = ModuleType("jittor._runtime.dispatch")
    dispatch.register_kernel = lambda *args, **kwargs: calls.append((args, kwargs))
    dispatch.native_rule = lambda rule: lambda predicate: rules.append((rule, predicate))
    monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)
    installer.install_kernels()
    assert [args[0] for args, _ in calls] == [
        "matmul", "int8_matmul", "linear_bias_accumulator", "batched_matmul", "misc.scan_2d",
        "misc.scan_2d", "tensor.cumsum", "tensor.cumprod"]
    assert all(args[1] == "rocm" for args, _ in calls)
    assert calls[0][1]["dtypes"] == {"float32", "float64", "float16", "bfloat16"}
    assert calls[1][1]["dtypes"] == {"int8"}
    assert calls[2][1]["dtypes"] == {"float32", "float16", "bfloat16"}
    assert calls[2][1]["supports"] is installer._supports_linear_bias
    assert rules == [
        ("rocm_linear_bias", installer._supports_linear_bias),
        ("rocm_matmul", installer._supports_matmul),
        ("rocm_batched_matmul", installer._supports_batched_matmul),
    ]
    assert calls[3][1]["dtypes"] == {"float32", "float16", "bfloat16"}
    assert calls[4][1]["dtypes"] == {"float16", "bfloat16", "float32", "float64", "int32", "int64"}
    axis_dtypes = {'float16', 'bfloat16', 'float32', 'int8', 'uint8',
                   'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'}
    assert all(entry[1]['dtypes'] == axis_dtypes for entry in calls[5:])
    assert calls[5][1]['priority'] > calls[4][1]['priority']
    a = SimpleNamespace(ndim=2, dtype="float32")
    assert installer._supports_matmul(a, a)
    assert not installer._supports_matmul(a, SimpleNamespace(ndim=3, dtype="float32"))
    assert not installer._supports_matmul(a, SimpleNamespace(ndim=2, dtype="float64"))
    higher = SimpleNamespace(ndim=3, dtype="float32")
    assert installer._supports_matmul(higher, a)
    assert not installer._supports_matmul(higher, a, True)
    assert not installer._supports_matmul(SimpleNamespace(ndim=3, dtype="float64"),
                                        SimpleNamespace(ndim=2, dtype="float64"))
    for shape in ((3, 4, 5), (2, 3, 4, 5)):
        batch_a = SimpleNamespace(ndim=len(shape), dtype="float32", shape=shape)
        batch_b = SimpleNamespace(ndim=len(shape), dtype="float32", shape=shape[:-2] + (5, 7))
        assert installer._supports_batched_matmul(batch_a, batch_b)
    assert not installer._supports_batched_matmul(a, a)
    batch_a = SimpleNamespace(ndim=4, dtype="float32", shape=(2, 1, 3, 4))
    for bad in (SimpleNamespace(ndim=4, dtype="float32", shape=(1, 3, 4, 5)),
                SimpleNamespace(ndim=3, dtype="float32", shape=(2, 4, 5)),
                SimpleNamespace(ndim=4, dtype="float64", shape=(2, 1, 4, 5))):
        assert not installer._supports_batched_matmul(batch_a, bad)


def test_gemm_layout_all_transposes_and_checked_dimensions(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler is required for ROCm row-major GEMM contract")
    source = tmp_path / "gemm_layout.cc"
    source.write_text(r'''
#include "hipblas/gemm_layout.h"
#include <cassert>
#include <vector>
using namespace jittor;
int main() {
    for (bool ta : {false, true}) for (bool tb : {false, true}) {
        const int m=3, n=5, k=4;
        const int ar=ta?k:m, ac=ta?m:k, br=tb?n:k, bc=tb?k:n;
        auto plan=hipblas_gemm_layout(ar, ac, br, bc, ta, tb);
        assert(plan.rows==m && plan.columns==n && plan.inner==k);
        std::vector<double> a(ar*ac), b(br*bc);
        for (unsigned i=0; i<a.size(); ++i) a[i]=int(i%7)-3;
        for (unsigned i=0; i<b.size(); ++i) b[i]=int(i%9)-4;
        for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
            double reference=0, column_major=0;
            for (int r=0; r<k; ++r) {
                reference += (ta?a[r*ac+i]:a[i*ac+r]) * (tb?b[j*bc+r]:b[r*bc+j]);
                column_major += (tb?b[r+j*plan.lda]:b[j+r*plan.lda])
                              * (ta?a[i+r*plan.ldb]:a[r+i*plan.ldb]);
            }
            assert(reference==column_major);
            assert(i*n+j==j+i*plan.ldc);
        }
    }
    auto empty=hipblas_gemm_layout(3, 0, 0, 5, false, false);
    assert(empty.inner==0 && empty.ldb==1 && empty.ldc==5);
    auto zero_rows=hipblas_gemm_layout(0, 4, 4, 5, false, false);
    assert(zero_rows.rows==0);
    int rejected=0;
    try { hipblas_gemm_layout(3, 4, 2, 5, false, false); }
    catch (const std::invalid_argument&) { ++rejected; }
    try { hipblas_gemm_layout(INT64_MAX, 4, 4, 5, false, false); }
    catch (const std::invalid_argument&) { ++rejected; }
    try { hipblas_gemm_layout(-1, 4, 4, 5, false, false); }
    catch (const std::invalid_argument&) { ++rejected; }
    assert(rejected==3);
}
''', encoding="utf-8")
    executable = tmp_path / "gemm_layout"
    subprocess.run([compiler, "-std=c++14", "-Wall", "-Werror",
                    "-I" + str(ROCM / "libraries"), str(source), "-o", str(executable)],
                   check=True, capture_output=True, text=True, timeout=30)
    subprocess.run([str(executable)], check=True, capture_output=True, timeout=10)


def test_inference_kernels_register_without_importing_tensor_implementations(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        'rocm_inference_registration_test', ROCM / 'kernels' / '__init__.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    rules = []
    dispatch = ModuleType('jittor._runtime.dispatch')
    dispatch.register_kernel = lambda *args, **kwargs: calls.append((args, kwargs))
    dispatch.native_rule = lambda name: lambda predicate: rules.append((name, predicate)) or predicate
    monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)
    module.install_kernels()
    assert rules == [
        ('rocm_conv2d', module._supports_conv2d),
        ('rocm_group_norm', module._supports_group_norm),
        ('rocm_layer_norm', module._supports_layer_norm),
    ]
    assert [args[0] for args, _ in calls] == [
        'linalg.vector_norm', 'nn.grid_sample', 'nn.grid_sample', 'nn.gelu.inference',
        'nn.gelu.training', 'nn.gelu_and_mul.inference',
        'nn.grad_norm.l2_squared', 'nn.grad_norm.narrow_l2', 'nn.clip_grad.scale',
        'nn.pool2d', 'nn.max_pool2d.torch_values',
        'nn.adaptive_avg_pool2d', 'nn.avg_pool3d',
        'nn.resize', 'nn.interpolate.inference',
        'nn.full_reduce', 'nn.full_reduce', 'nn.axis_reduce', 'nn.spatial_mean',
        'nn.fused_attention', 'nn.fused_attention_gqa', 'nn.memory_efficient_attention',
        'nn.fused_attention', 'nn.fused_attention_gqa',
        'tensor.concat', 'tensor.stack', 'tensor.unique', 'tensor.concat.strided_inference',
        'nn.hardswish', 'nn.hardsigmoid', 'nn.silu.inference',
        'nn.silu', 'nn.softplus', 'nn.silu_and_mul', 'nn.silu_and_mul.split',
        'nn.rotary_embedding.inference', 'nn.neox_rope.inference',
        'nn.interleaved_rope.inference', 'nn.partial_rotary_embedding.inference',
        'nn.neox_rope_concat.inference',
        'nn.math_attention.training', 'nn.math_attention.inference',
        'rnn', 'linalg.svd_reduced', 'linalg_solve', 'linalg_inv', 'nn.gated_delta.decode.inference',
        'nn.gated_delta.chunk',
        'linalg.solve_triangular', 'nn.rms_norm.inference',
        'nn.rms_norm.single_round.inference', 'nn.rms_norm.gated.inference',
        'nn.rms_norm.training', 'nn.rms_norm.single_round.training', 'nn.add_rms_norm.training',
        'nn.add_rms_norm.inference', 'nn.add_rms_norm.single_round.inference',
        'nn.rms_norm.weightless.inference', 'nn.multihead_rms_norm.inference',
        'tensor.gather', 'nn.softmax',
        'nn.softmax', 'nn.logsumexp', 'nn.cross_entropy.rows', 'conv2d',
        'conv2d', 'conv3d', 'conv_transpose2d', 'conv_transpose3d',
        'nn.group_norm.training', 'nn.group_norm', 'nn.group_norm', 'nn.group_norm', 'nn.layer_norm.inference',
        'nn.layer_norm.training', 'nn.add_layer_norm.amp_training',
        'nn.layer_norm.modulated', 'nn.layer_norm.modulated.mixed',
        'nn.batch_norm.training.statistics',
        'nn.causal_conv1d.decode', 'linalg.cdist_l2.inference']
    assert all(args[1] == 'rocm' for args, _ in calls)
    expected = {'linalg.vector_norm': {'float32', 'float16', 'bfloat16'},
                'nn.gelu.inference': {'float16', 'bfloat16'},
                'nn.gelu_and_mul.inference': {'float16', 'bfloat16'},
                'nn.grad_norm.l2_squared': {'float32'},
                'nn.full_reduce': {'float32'},
                'nn.axis_reduce': {'float32', 'float16', 'bfloat16'},
                'nn.spatial_mean': {'float16', 'bfloat16'}, 'nn.pool2d': {'float16', 'bfloat16'},
                'nn.max_pool2d.torch_values': {'float16', 'bfloat16'},
                'nn.rotary_embedding.inference': {'float32', 'float16', 'bfloat16', 'int32', 'int64'},
                'nn.partial_rotary_embedding.inference': {'float32'},
                'nn.cross_entropy.rows': {'float32', 'float16', 'bfloat16', 'int32', 'int64'},
                'nn.fused_attention': {'float16', 'bfloat16'},
                'nn.fused_attention_gqa': {'float16', 'bfloat16'},
                'nn.memory_efficient_attention': {'float16', 'bfloat16'}, 'rnn': {'float32'},
                'nn.math_attention.training': {'float32', 'float16', 'bfloat16', 'bool'},
                'nn.math_attention.inference': {'float32', 'float16', 'bfloat16', 'bool'},
                'linalg.solve_triangular': {'float32'}, 'linalg.cdist_l2.inference': {'float32', 'float64'},
                'linalg.svd_reduced': {'float32'}, 'linalg_solve': {'float32'}, 'linalg_inv': {'float32'},
                'tensor.gather': {'float32', 'float16', 'bfloat16', 'int32', 'int64'},
                'tensor.concat': {'bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32',
                                  'int64', 'uint64', 'float16', 'bfloat16', 'float32', 'float64'},
                'tensor.stack': {'bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32',
                                 'int64', 'uint64', 'float16', 'bfloat16', 'float32', 'float64'},
                'tensor.unique': {'bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32',
                                  'int64', 'uint64', 'float16', 'bfloat16', 'float32', 'float64'},
                'nn.batch_norm.training.statistics': {'float32', 'float16'}}
    for args, kwargs in calls:
        op_name, impl = args[0], args[2]
        if op_name in ('conv3d', 'conv_transpose2d', 'conv_transpose3d') or (op_name == 'conv2d' and kwargs['priority'] == 50):
            assert kwargs['dtypes'] == {'float16', 'float32', 'bfloat16', 'float64'}
            if op_name == 'conv2d':
                assert impl is not module._conv2d
        elif op_name == 'nn.grid_sample' and kwargs['priority'] == 90:
            assert kwargs['dtypes'] == {'float32'}
        elif op_name == 'nn.group_norm' and kwargs['priority'] in (105, 110):
            assert kwargs['dtypes'] == {'float16'}
        elif op_name in ('nn.fused_attention', 'nn.fused_attention_gqa') and kwargs['priority'] == 90:
            assert kwargs['dtypes'] == {'float16', 'bfloat16', 'bool', 'float32'}  # operands plus mask
        else:
            assert kwargs['dtypes'] == expected.get(op_name, {'float32', 'float16', 'bfloat16'})
