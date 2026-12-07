"""Source contracts only: this module never imports a Runtime or a fake Tensor."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def _tree(relative):
    return ast.parse((ROOT / relative).read_text(encoding="utf-8"))


def _function(tree, name):
    return next(node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)


def _class(tree, name):
    return next(node for node in ast.walk(tree)
                if isinstance(node, ast.ClassDef) and node.name == name)


class _Names(ast.NodeTransformer):
    def visit_Name(self, node):
        replacements = {"_BFloat16MatmulAccumulator": "Accumulator",
                        "BFloat16MatmulAccumulatorACL": "Accumulator",
                        "_jittor_dtype_name": "dtype_name"}
        return ast.copy_location(ast.Name(id=replacements.get(node.id, node.id), ctx=node.ctx), node)


def _body(function):
    return ast.dump(_Names().visit(ast.Module(body=function.body, type_ignores=[])),
                    include_attributes=False)


def test_acl_registration_has_the_same_dtype_guard_as_native_cpu():
    install = (ROOT / "backends/acl/kernels/install.py").read_text()
    assert '("linear_bias_accumulator", neural.linear_bias_accumulator_acl)' in install
    assert 'register_kernel(' in install and 'operation, "acl", implementation' in install
    assert 'if implementation is neural.linear_bias_accumulator_acl else' in install
    native = _function(_tree("python/jittor/nn/functional/linear.py"), "_supports_cpu_bias_accumulator")
    acl = _function(_tree("backends/acl/kernels/neural.py"), "linear_bias_accumulator_supported")
    assert _body(native) == _body(acl)


def test_acl_accumulator_preserves_native_saved_values_and_recursive_gradients():
    native = _class(_tree("python/jittor/nn/functional/matrix.py"), "_BFloat16MatmulAccumulator")
    acl = _class(_tree("backends/acl/kernels/ops/matmul_op.py"), "BFloat16MatmulAccumulatorACL")
    for name in ("_run_call", "grad"):
        assert _body(_function(native, name)) == _body(_function(acl, name))


def test_acl_matmul_uses_bf16_operands_and_explicit_fp32_output_with_original_flags():
    execute = _function(_class(_tree("backends/acl/kernels/ops/matmul_op.py"),
                               "BFloat16MatmulAccumulatorACL"), "execute")
    code = ast.unparse(execute)
    assert "jt.empty(shape, 'float32')" in code
    assert "jt.zeros(shape, 'float32')" in code  # empty contractions stay inside Function
    calls = [n for n in ast.walk(execute) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "acl_code"]
    assert len(calls) == 1 and calls[0].args[0].value == "MatMul"
    keywords = {n.arg: n.value for n in calls[0].keywords}
    attrs = {key.value: value for key, value in zip(keywords["attributes"].keys,
                                                  keywords["attributes"].values)}
    assert attrs["mode"].value == 1
    assert ast.unparse(attrs["cube_math_type"]) == "int(_allow_reduced_precision())"
    assert ast.unparse(keywords["inputs"]) == "[a.contiguous(), b.contiguous()]"
    assert ".float32(" not in code and ".cast(" not in code  # no FP32 operand promotion


def test_bias_rounding_is_inside_linear_and_residual_remains_an_original_separate_add():
    function = _function(_tree("backends/acl/kernels/neural.py"), "linear_bias_accumulator_acl")
    code = ast.unparse(function)
    assert "jt.flag_scope(amp_reg=0)" in code
    assert "value.cast('bfloat16')" in code
    assert "(product + bias.float32()).cast('bfloat16')" in code
    assert "rows *= int(extent)" in code and "x.reshape((rows, x.shape[-1]))" in code
    assert "BFloat16MatmulAccumulatorACL.apply" in code
    assert "residual" not in [arg.arg for arg in function.args.args]
    # Original shared operator still validates shapes before calling the selected accumulator.
    tree = _tree("python/jittor/nn/functional/linear.py")
    public = ast.unparse(_function(tree, "linear"))
    assert "return _unpacked_linear(x, weight, bias)" in public
    native = ast.unparse(_function(tree, "_unpacked_linear"))
    assert native.index("_check_matmul_shapes(") < native.index("return accumulator_kernel(")


def test_new_acl_paths_have_no_readback_sync_or_exception_fallback():
    nodes = [_class(_tree("backends/acl/kernels/ops/matmul_op.py"), "BFloat16MatmulAccumulatorACL")]
    neural = _tree("backends/acl/kernels/neural.py")
    nodes += [_function(neural, name) for name in
              ("linear_bias_accumulator_supported", "linear_bias_accumulator_acl")]
    for node in nodes:
        assert not any(isinstance(item, (ast.Try, ast.ExceptHandler)) for item in ast.walk(node))
        for item in ast.walk(node):
            if isinstance(item, ast.Attribute):
                assert item.attr not in {"numpy", "tolist", "cpu", "sync", "sync_all", "data_ptr"}
