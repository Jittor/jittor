"""Exercise the bridge's real binding path without a compiler or GPU launch."""
import ast
import importlib.util
import inspect
import os
from pathlib import Path
import sys
import types
from unittest import mock

import pytest


class Operand:
    device_id = 0


class CapturedCompile(Exception):
    pass


@pytest.fixture
def bind_launch():
    path = Path(__file__).resolve().parents[2] / "triton/backend.py"
    tree = ast.parse(path.read_text())
    definitions = [node for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                   and node.name in {"_run", "_scalar_sig", "_launch_alignment", "JittorTritonError"}]
    namespace = {
        "os": os,
        "_is_tensor": lambda value: isinstance(value, Operand),
        "_tensor_is_cuda": lambda value: True,
        "_ptr_sig": lambda value: "*fp32",
        "_tensor_ptr": lambda value: 0x1000,
        "_is_var": lambda value: False,
        "_stats_on": lambda: False,
        "_fast_sync_enabled": lambda: True,
        "_sync_before_launch_enabled": lambda fast_sync: False,
        "_Driver": types.SimpleNamespace(get=lambda device: types.SimpleNamespace(ensure_ctx=lambda: None)),
    }
    spec = importlib.util.spec_from_file_location(
        "triton_argument_binding", path.with_name("argument_binding.py"))
    binding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(binding)
    namespace["bind_arguments"] = binding.bind_arguments
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)

    def compile_kernel(kernel, signature, constants, options, device, aligned=()):
        raise CapturedCompile(signature, constants, options, device)

    namespace["_compile"] = compile_kernel

    def capture(kernel, args, kwargs):
        jittor = types.ModuleType("jittor")
        jittor.sync_all = mock.Mock()
        with mock.patch.dict(sys.modules, {"jittor": jittor}):
            with pytest.raises(CapturedCompile) as captured:
                namespace["_run"](kernel, args, kwargs, (1,))
        return captured.value.args

    capture.error = namespace["JittorTritonError"]
    return capture


def test_cached_signature_binds_defaults_keywords_and_constexpr_without_inspection(bind_launch):
    def function(pointer, count=3, *, optional=None, BLOCK: "tl.constexpr" = 64):
        pass

    # The kernel's public cached Signature still requires a positional pointer.
    signature = inspect.signature(function)
    parameters = list(signature.parameters.values())
    parameters[0] = parameters[0].replace(kind=inspect.Parameter.POSITIONAL_ONLY)
    signature = signature.replace(parameters=parameters)
    kernel = types.SimpleNamespace(fn=function, signature=signature)
    with mock.patch.object(inspect, "signature", side_effect=AssertionError("reinspected kernel")):
        signature, constants, options, device = bind_launch(kernel, (Operand(),), {"num_warps": 4})
        assert signature == {"pointer": "*fp32", "count": "i32", "optional": "constexpr", "BLOCK": "constexpr"}
        assert constants == {"optional": None, "BLOCK": 64}
        assert options == {"num_warps": 4}
        assert device == 0
        _, constants, _, _ = bind_launch(kernel, (Operand(), 5), {"BLOCK": 128})
        assert constants == {"optional": None, "BLOCK": 128}
        for args, kwargs in (((Operand(), 5), {"count": 6}), ((), {"pointer": Operand()}),
                             ((Operand(),), {"unknown": 1}), ((), {})):
            with pytest.raises(bind_launch.error, match="could not bind args"):
                bind_launch(kernel, args, kwargs)


def test_upstream_param_constexpr_metadata_remains_authoritative(bind_launch):
    def function(pointer, count=3):
        pass

    kernel = types.SimpleNamespace(
        fn=function, signature=inspect.signature(function),
        params=[types.SimpleNamespace(name="pointer", is_constexpr=False),
                types.SimpleNamespace(name="count", is_constexpr=True)])
    _, constants, _, _ = bind_launch(kernel, (Operand(),), {})
    assert constants == {"count": 3}


def test_cached_signature_lifetime_matches_upstream_and_replacement_is_observed(bind_launch):
    def function(pointer, BLOCK: "tl.constexpr" = 64):
        pass

    kernel = types.SimpleNamespace(fn=function, signature=inspect.signature(function))
    function.__defaults__ = (128,)
    assert bind_launch(kernel, (Operand(),), {})[1] == {"BLOCK": 64}
    kernel.signature = inspect.signature(function)
    assert bind_launch(kernel, (Operand(),), {})[1] == {"BLOCK": 128}


@pytest.mark.parametrize("signature", [None, "unrelated callable attribute"])
def test_uncached_callable_inspection_stays_live_and_runs_once(bind_launch, signature):
    def function(pointer, BLOCK: "tl.constexpr" = 64):
        pass

    kernel = types.SimpleNamespace(fn=function, signature=signature)
    with mock.patch.object(inspect, "signature", wraps=inspect.signature) as inspect_call:
        assert bind_launch(kernel, (Operand(),), {})[1] == {"BLOCK": 64}
        function.__defaults__ = (128,)
        assert bind_launch(kernel, (Operand(),), {})[1] == {"BLOCK": 128}
        assert inspect_call.call_count == 2


def test_bare_callable_remains_supported(bind_launch):
    def function(pointer, BLOCK: "tl.constexpr" = 64):
        pass

    assert bind_launch(function, (Operand(),), {})[1] == {"BLOCK": 64}


def test_tensor_inventory_preserves_device_and_missing_operand_checks(bind_launch):
    def function(left, right=None):
        pass

    kernel = types.SimpleNamespace(fn=function, signature=inspect.signature(function))
    other = Operand()
    other.device_id = 1
    with pytest.raises(bind_launch.error, match="operands on devices 0 and 1"):
        bind_launch(kernel, (Operand(), other), {})
    with pytest.raises(bind_launch.error, match="no tensor arguments"):
        bind_launch(kernel, (3,), {})
    assert bind_launch(kernel, (other, None), {})[3] == 1


def test_ttir_written_param_analysis_soundness():
    from jittor.compat.triton import backend

    ttir_add = """
    module {
      tt.func public @add(%X: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.contiguity = 16 : i32} loc("X"), %Y: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("Y"), %O: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("O")) attributes {noinline = false} {
        %0 = tt.splat %O : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
        %1 = tt.splat %X : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
        %2 = tt.load %1 : tensor<128x!tt.ptr<f32>>
        %3 = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
        %4 = tt.load %3 : tensor<128x!tt.ptr<f32>>
        %5 = arith.addf %2, %4 : tensor<128xf32>
        tt.store %0, %5 : tensor<128x!tt.ptr<f32>>
        tt.return
      }
    }
    """
    assert backend._analyze_ttir_written_params(ttir_add, 3) == frozenset({2})

    ttir_loop_and_atomic = """
    module {
      tt.func public @k(%A: !tt.ptr<f32>, %Out: !tt.ptr<f32>, %N: i32) {
        %p0 = tt.make_tensor_ptr %A, [%N], [%N], [%N] : <!tt.ptr<f32>>
        %res = scf.for %iv = %c0 to %N step %c16 iter_args(%p = %p0) -> (!tt.ptr<f32>) {
          %v = tt.load %p : !tt.ptr<f32>
          %pn = tt.advance %p, [%c16] : <!tt.ptr<f32>>
          scf.yield %pn : !tt.ptr<f32>
        }
        %o0 = tt.addptr %Out, %N : !tt.ptr<f32>, i32
        %old = tt.atomic_rmw fadd, relaxed, gpu, %o0, %val : (!tt.ptr<f32>, f32) -> f32
        tt.return
      }
    }
    """
    assert backend._analyze_ttir_written_params(ttir_loop_and_atomic, 3) == frozenset({1})

    ttir_int_to_ptr = """
    module {
      tt.func public @unsafe(%A: !tt.ptr<f32>) {
        %p = tt.int_to_ptr %c0 : i64 -> !tt.ptr<f32>
        tt.store %p, %v : !tt.ptr<f32>
        tt.return
      }
    }
    """
    assert backend._analyze_ttir_written_params(ttir_int_to_ptr, 1) is None

    # D-1: scf.if must union yielded pointer provenance from both then and else arms.
    ttir_if_else = """
    module {
      tt.func public @choose(%a: !tt.ptr<i32>, %b: !tt.ptr<i32>, %flag: i1, %v: i32) {
        %p = scf.if %flag -> (!tt.ptr<i32>) {
          scf.yield %a : !tt.ptr<i32>
        } else {
          scf.yield %b : !tt.ptr<i32>
        }
        tt.store %p, %v : !tt.ptr<i32>
        tt.return
      }
    }
    """
    assert backend._analyze_ttir_written_params(ttir_if_else, 4) == frozenset({0, 1})

    # Nested scf.for and scf.while inside scf.if arms preserve provenance across all arms.
    ttir_nested = """
    module {
      tt.func public @nested(%a: !tt.ptr<i32>, %b: !tt.ptr<i32>, %c: !tt.ptr<i32>, %flag: i1, %n: i32, %v: i32) {
        %p = scf.if %flag -> (!tt.ptr<i32>) {
          %r1 = scf.for %iv = %c0 to %n step %c1 iter_args(%cur = %a) -> (!tt.ptr<i32>) {
            %nxt = tt.addptr %cur, %c1 : !tt.ptr<i32>, i32
            scf.yield %nxt : !tt.ptr<i32>
          }
          scf.yield %r1 : !tt.ptr<i32>
        } else {
          %r2 = scf.while (%w = %b) : (!tt.ptr<i32>) -> (!tt.ptr<i32>) {
            scf.condition(%flag) %w : !tt.ptr<i32>
          } do {
          ^bb0(%dw: !tt.ptr<i32>):
            %dw2 = tt.addptr %dw, %c1 : !tt.ptr<i32>, i32
            scf.yield %dw2 : !tt.ptr<i32>
          }
          scf.yield %r2 : !tt.ptr<i32>
        }
        %unused = tt.load %c : !tt.ptr<i32>
        tt.store %p, %v : !tt.ptr<i32>
        tt.return
      }
    }
    """
    assert backend._analyze_ttir_written_params(ttir_nested, 6) == frozenset({0, 1})

    # Multi-result scf.if (%0:2 / %0#1) tracks each result slot independently.
    ttir_multi_res = """
    module {
      tt.func public @multi(%a: !tt.ptr<i32>, %b: !tt.ptr<i32>, %flag: i1, %v: i32) {
        %0:2 = scf.if %flag -> (i32, !tt.ptr<i32>) {
          scf.yield %v, %a : i32, !tt.ptr<i32>
        } else {
          scf.yield %v, %b : i32, !tt.ptr<i32>
        }
        tt.store %0#1, %0#0 : !tt.ptr<i32>
        tt.return
      }
    }
    """
    assert backend._analyze_ttir_written_params(ttir_multi_res, 4) == frozenset({0, 1})

    # Unstructured cf.br falls back conservatively to None.
    ttir_cf = """
    module {
      tt.func public @cfg(%a: !tt.ptr<i32>, %v: i32) {
        cf.br ^bb1(%a : !tt.ptr<i32>)
      ^bb1(%p: !tt.ptr<i32>):
        tt.store %p, %v : !tt.ptr<i32>
        tt.return
      }
    }
    """
    assert backend._analyze_ttir_written_params(ttir_cf, 2) is None


def test_scalar_sig_and_pack_scalar_unsigned_64bit():
    import ctypes
    from jittor.compat.triton import backend

    assert backend._scalar_sig(-(2 ** 31)) == "i32"
    assert backend._scalar_sig((2 ** 31) - 1) == "i32"
    assert backend._scalar_sig(2 ** 31) == "i64"
    assert backend._scalar_sig(-(2 ** 63)) == "i64"
    assert backend._scalar_sig((2 ** 63) - 1) == "i64"
    assert backend._scalar_sig(2 ** 63) == "u64"
    assert backend._scalar_sig((2 ** 64) - 1) == "u64"
    for oob in (-(2 ** 63) - 1, 2 ** 64):
        with pytest.raises(OverflowError):
            backend._scalar_sig(oob)
    packed = backend._pack_scalar("u64", (1 << 63) + 1)
    assert isinstance(packed, ctypes.c_uint64)
    assert packed.value == (1 << 63) + 1


def test_declared_num_warps_and_num_stages_params_are_bound_not_consumed(bind_launch):
    def function(dst, num_warps: "tl.constexpr" = 4, num_stages: "tl.constexpr" = 2):
        pass

    kernel = types.SimpleNamespace(fn=function, signature=inspect.signature(function))
    signature, constants, options, _ = bind_launch(
        kernel, (Operand(),), {"num_warps": 8, "num_stages": 5})
    assert signature == {"dst": "*fp32", "num_warps": "constexpr", "num_stages": "constexpr"}
    assert constants == {"num_warps": 8, "num_stages": 5}
    assert options == {}
