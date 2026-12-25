"""Exercise native NN ownership and the real Python registry on the host."""

from types import SimpleNamespace

import numpy as np
import pytest

import jittor as jt
from jittor._runtime import dispatch
from jittor.nn.functional import matrix
from jittor.nn.serving_ops import rotary_emb

from _helpers.acl_routing import acl_registry


def tensor(shape, dtype="float32"):
    return jt.zeros(shape, dtype=dtype)


@pytest.fixture
def routing():
    seen = []
    marker = tensor((1,))
    with acl_registry() as install:
        def register(key):
            def implementation(*args, **kwargs):
                seen.append((key, args, kwargs))
                return marker
            install(key, implementation)

        yield SimpleNamespace(seen=seen, marker=marker, register=register)


@pytest.mark.parametrize("name,key,kwargs", [
    ("relu", "nn.relu", {}),
    ("leaky_relu", "nn.leaky_relu", {"negative_slope": 0.2}),
    ("silu", "nn.silu", {}),
])
def test_activation_function_and_existing_class_share_registration(routing, monkeypatch, name, key, kwargs):
    from jittor._core import arg_policy

    def reject_inplace(api, parameter, value, consequence):
        assert parameter == "inplace" and value is True
        raise ValueError("non-default inplace rejected before dispatch")

    # A rejecting policy makes the order observable even though the
    # default policy warns and accepts the argument.
    monkeypatch.setattr(arg_policy, "ignored", reject_inplace)
    routing.register(key)
    function = getattr(jt.nn, name)
    classes = {"relu": "ReLU", "leaky_relu": "LeakyReLU", "silu": "SiLU"}
    original_class = getattr(jt.nn, classes[name])
    instance = original_class(**kwargs)
    x = tensor((2, 4))
    assert instance.execute(x) is routing.marker
    assert type(instance) is original_class
    assert routing.seen[-1][1][0] is x
    if name == "leaky_relu":
        assert routing.seen[-1][2]["scale"] == 0.2
    with pytest.raises(ValueError, match="inplace"):
        function(x, inplace=True)
    assert len(routing.seen) == 1


def test_resize_validates_geometry_and_mode_before_the_registered_kernel(routing):
    function = jt.nn.resize
    routing.register("nn.resize")
    x = tensor((1, 3, 4, 5))
    assert function(x, (8, 10)) is routing.marker
    assert routing.seen[0][1] == (x, (8, 10), "nearest", False, False)
    for image, size, mode in ((tensor((3, 4, 5)), (8, 10), "nearest"),
                               (x, (0, 10), "nearest"), (x, (8, 10), "bad")):
        with pytest.raises((ValueError, RuntimeError)):
            function(image, size, mode)
    assert len(routing.seen) == 1


def test_pool_keeps_the_native_module_and_routes_after_validation(routing):
    routing.register("nn.pool2d")
    original_class = jt.nn.Pool
    pool = original_class((2, 3), stride=(2, 1), return_indices=True)
    x = tensor((1, 2, 8, 10))
    assert pool.execute(x) is routing.marker
    assert type(pool) is original_class
    assert routing.seen[0][1] == (x, (2, 3), (2, 1), (0, 0), None, True,
                                  False, True, "maximum")
    with pytest.raises(RuntimeError):
        original_class(0)
    with pytest.raises(RuntimeError):
        pool.execute(tensor((1, 2, 1, 1)))
    assert len(routing.seen) == 1


def test_average_pooling_uses_the_same_registry_without_duplicating_math(routing):
    routing.register("nn.pool2d")
    x = tensor((1, 2, 8, 10))
    assert jt.nn.avg_pool2d(x, 2, count_include_pad=False) is routing.marker
    assert routing.seen[0][1] == (x, (2, 2), (2, 2), (0, 0), None, False,
                                  False, False, "mean")
    with pytest.raises(RuntimeError, match="kernel_size"):
        jt.nn.avg_pool2d(x, 0)
    assert len(routing.seen) == 1


def test_conv_module_preserves_parameter_objects_and_public_geometry_checks(routing):
    routing.register("conv2d")
    cls = jt.nn.Conv
    instance = cls(2, 4, 3)
    parameters = instance.weight, instance.bias
    x = tensor((1, 2, 8, 10))
    assert instance.execute(x) is routing.marker
    assert (instance.weight, instance.bias) == parameters
    assert type(instance) is cls
    assert routing.seen[-1][1][1:3] == parameters
    with pytest.raises(ValueError, match="4-D weight"):
        jt.nn.conv2d(x, tensor((4, 2, 3)))
    with pytest.raises(ValueError, match="positive"):
        jt.nn.conv2d(x, parameters[0], stride=0)
    assert len(routing.seen) == 1


def test_layer_norm_keeps_affine_parameters_and_validates_before_dispatch(routing, monkeypatch):
    routing.register("nn.layer_norm.training")
    from jittor.nn.functional import normalization

    def training(*args):
        return dispatch.try_dispatch("nn.layer_norm.training", *args)

    monkeypatch.setattr(normalization, "_layer_norm_cuda", training)
    monkeypatch.setattr(normalization, "_layer_norm_no_grad_cuda", lambda *args: None)
    cls = jt.nn.LayerNorm
    layer = cls((4,))
    parameters = layer.weight, layer.bias
    x = tensor((2, 4))
    assert layer.execute(x) is routing.marker
    assert type(layer) is cls
    assert (layer.weight, layer.bias) == parameters
    with pytest.raises(ValueError, match="normalized_shape"):
        jt.nn.layer_norm(x, (3,), *parameters)
    assert len(routing.seen) == 1

    # With gradients disabled only the inference relay can answer.
    monkeypatch.setattr(normalization, "_layer_norm_no_grad_cuda", lambda *args: routing.marker)
    seen_before = len(routing.seen)
    with jt.no_grad():
        assert jt.nn.layer_norm(x, (4,), *parameters) is routing.marker
    assert len(routing.seen) == seen_before, (
        "the training relay was dispatched for a call that cannot use it")


def test_matmul_bmm_and_transpose_reuse_existing_keys(routing):
    routing.register("matmul")
    routing.register("batched_matmul")
    for name, a, b, key in (
        ("matmul", tensor((2, 3)), tensor((3, 4)), "matmul"),
        ("matmul_transpose", tensor((2, 3)), tensor((4, 3)), "matmul"),
        ("bmm", tensor((2, 3, 4)), tensor((2, 4, 5)), "batched_matmul"),
        ("bmm_transpose", tensor((2, 3, 4)), tensor((2, 5, 4)), "batched_matmul"),
    ):
        assert getattr(matrix, name)(a, b) is routing.marker
        assert routing.seen[-1][0] == key
        lhs, rhs, transpose_a, transpose_b = routing.seen[-1][1]
        assert lhs is a and rhs is b
        assert not transpose_a and transpose_b == name.endswith("_transpose")
    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        matrix.matmul(tensor((2, 3)), tensor((4, 5)))
    assert len(routing.seen) == 4


def test_dropout_keeps_the_native_probability_and_training_owner(routing):
    cls = jt.nn.Dropout
    layer = cls(p=0.3, is_train=False)
    x = tensor((2, 3))
    assert layer.execute(x) is x
    assert type(layer) is cls
    assert layer.p == 0.3 and layer.is_train is False
    with pytest.raises(jt.JittorValueError, match="probability"):
        cls(p=2)


def test_softmax_uses_existing_key_after_public_axis_validation(routing, monkeypatch):
    from jittor.backends.cuda.kernels.nn import softmax_cuda

    def relay(x, **kwargs):
        return dispatch.try_dispatch("nn.softmax", x, **kwargs)

    monkeypatch.setattr(softmax_cuda, "_softmax_v1", relay)
    routing.register("nn.softmax")
    x = tensor((2, 3))
    assert jt.nn.softmax(x, log=True) is routing.marker
    assert routing.seen[0][2] == {"dim": 1, "log": True}
    with pytest.raises(IndexError, match="dimension"):
        jt.nn.softmax(x, dim=2)
    assert len(routing.seen) == 1


def test_sdpa_validates_dtype_and_dropout_before_registered_attention(routing):
    function = jt.nn.scaled_dot_product_attention
    routing.register("nn.scaled_dot_product_attention")
    query, key, value = tensor((1, 2, 4, 8)), tensor((1, 2, 4, 8)), tensor((1, 2, 4, 8))
    assert function(query, key, value, is_causal=True) is routing.marker
    assert routing.seen[0][2] == {"attn_mask": None, "dropout_p": 0.0,
                                  "is_causal": True, "scale": None}
    with pytest.raises(RuntimeError, match="same dtype"):
        function(query, tensor(key.shape, "float16"), value)
    with pytest.raises(ValueError, match="probability"):
        function(query, key, value, dropout_p=2)
    assert len(routing.seen) == 1


def test_rotary_embedding_has_a_stable_native_entry_and_rejects_missing_tables(routing):
    function = rotary_emb
    routing.register("nn.rotary_emb")
    xq, xk = tensor((1, 2, 3, 64)), tensor((1, 1, 3, 64))
    sin, cos = tensor((1, 1, 3, 64)), tensor((1, 1, 3, 64))
    assert function(xq, xk, freq_sin=sin, freq_cos=cos) is routing.marker
    assert routing.seen[0][1] == (xq, xk, None, sin, cos)
    with pytest.raises(ValueError, match="requires"):
        function(xq, xk)
    assert len(routing.seen) == 1


def test_rotary_generic_math_is_available_without_an_acl_registration(routing):
    query = jt.array([[1, 2, 3, 4]], dtype="float32")
    key = jt.array([[5, 6, 7, 8]], dtype="float32")
    routing.register("nn.rotary_emb")
    with dispatch.override_kernel("nn.rotary_emb", "acl", None):
        actual_query, actual_key = rotary_emb(query, key, freq_cos=jt.zeros((1, 4)),
                                              freq_sin=jt.ones((1, 4)))
    assert not routing.seen
    np.testing.assert_array_equal(actual_query.numpy(), [[-3, -4, 1, 2]])
    np.testing.assert_array_equal(actual_key.numpy(), [[-7, -8, 5, 6]])
