"""Regression tests for nn factory kwargs, InstanceNorm spatial=1, MHA mask dtypes, and Transformer causal hints."""

import copy
import pickle
import pytest
import torch
import torch.nn as nn

from _device_assertions import DEVICES, require_physical_device, require_residency


FACTORY_CASES = (
    ("rmsnorm", nn.RMSNorm, (4,), {}),
    ("syncbatchnorm", nn.SyncBatchNorm, (4,), {}),
    ("convtranspose1d", nn.ConvTranspose1d, (2, 3, 3), {}),
    ("convtranspose2d", nn.ConvTranspose2d, (2, 3, 3), {}),
    ("convtranspose3d", nn.ConvTranspose3d, (2, 3, 3), {}),
    ("rnn", nn.RNN, (4, 4, 1), {}),
    ("lstm", nn.LSTM, (4, 4, 1), {}),
    ("gru", nn.GRU, (4, 4, 1), {}),
    ("rnncell", nn.RNNCell, (4, 4), {}),
    ("lstmcell", nn.LSTMCell, (4, 4), {}),
    ("grucell", nn.GRUCell, (4, 4), {}),
    ("prelu", nn.PReLU, (3,), {}),
    ("bilinear", nn.Bilinear, (3, 4, 5), {}),
    ("tf_enc_layer", nn.TransformerEncoderLayer, (8, 2), {"dim_feedforward": 16, "dropout": 0.0}),
    ("tf_dec_layer", nn.TransformerDecoderLayer, (8, 2), {"dim_feedforward": 16, "dropout": 0.0}),
    ("transformer", nn.Transformer, (8, 2, 1, 1), {"dim_feedforward": 16, "dropout": 0.0}),
    ("linear_control", nn.Linear, (4, 4), {}),
    ("layernorm_control", nn.LayerNorm, (4,), {}),
    ("mha_control", nn.MultiheadAttention, (8, 2), {}),
    ("batchnorm2d_control", nn.BatchNorm2d, (4,), {}),
    ("conv2d_control", nn.Conv2d, (2, 3, 3), {}),
    ("conv3d_control", nn.Conv3d, (2, 3, 3), {}),
)


@pytest.mark.parametrize(("name", "cls", "args", "extra_kw"), FACTORY_CASES)
def test_nn_constructors_accept_meta_and_dtype_kwargs(name, cls, args, extra_kw):
    meta_mod = cls(*args, device="meta", **extra_kw)
    meta_params = list(meta_mod.parameters())
    assert meta_params, name
    assert {p.device.type for p in meta_params} == {"meta"}
    for _, buf in meta_mod.named_buffers():
        if buf is not None:
            assert buf.device.type == "meta"

    copied = copy.deepcopy(meta_mod)
    assert {p.device.type for p in copied.parameters()} == {"meta"}
    unpickled = pickle.loads(pickle.dumps(meta_params[0]))
    assert unpickled.device.type == "meta"
    assert tuple(unpickled.shape) == tuple(meta_params[0].shape)

    f64_mod = cls(*args, dtype=torch.float64, **extra_kw)
    f64_params = list(f64_mod.parameters())
    assert f64_params, name
    assert {p.dtype for p in f64_params} == {torch.float64}
    for _, buf in f64_mod.named_buffers():
        if buf is not None and buf.is_floating_point():
            assert buf.dtype == torch.float64


@pytest.mark.parametrize("device", DEVICES)
def test_nn_constructors_place_parameters_and_run_forward_on_device(device):
    device = require_physical_device(device)
    for _, cls, args, extra_kw in FACTORY_CASES:
        mod = cls(*args, device=device, **extra_kw)
        for param in mod.parameters():
            require_residency(param, device)
        for _, buf in mod.named_buffers():
            if buf is not None:
                require_residency(buf, device)

    x_rms = nn.RMSNorm(4, device=device)(torch.ones(2, 4, device=device))
    require_residency(x_rms, device)
    assert tuple(x_rms.shape) == (2, 4)

    x_sbn = nn.SyncBatchNorm(4, device=device).eval()(torch.ones(2, 4, 3, 3, device=device))
    require_residency(x_sbn, device)
    assert tuple(x_sbn.shape) == (2, 4, 3, 3)

    x_ct1 = nn.ConvTranspose1d(2, 3, 3, device=device)(torch.ones(2, 2, 5, device=device))
    require_residency(x_ct1, device)
    assert tuple(x_ct1.shape) == (2, 3, 7)

    x_ct2 = nn.ConvTranspose2d(2, 3, 3, device=device)(torch.ones(2, 2, 5, 5, device=device))
    require_residency(x_ct2, device)
    assert tuple(x_ct2.shape) == (2, 3, 7, 7)

    x_ct3 = nn.ConvTranspose3d(2, 3, 3, device=device)(torch.ones(2, 2, 4, 4, 4, device=device))
    require_residency(x_ct3, device)
    assert tuple(x_ct3.shape) == (2, 3, 6, 6, 6)

    x_seq = torch.ones(3, 2, 4, device=device)
    for rnn_cls in (nn.RNN, nn.LSTM, nn.GRU):
        out, _ = rnn_cls(4, 4, 1, device=device)(x_seq)
        require_residency(out, device)
        assert tuple(out.shape) == (3, 2, 4)

    x_step = torch.ones(2, 4, device=device)
    require_residency(nn.RNNCell(4, 4, device=device)(x_step), device)
    require_residency(nn.GRUCell(4, 4, device=device)(x_step), device)
    require_residency(nn.LSTMCell(4, 4, device=device)(x_step)[0], device)
    require_residency(nn.PReLU(3, device=device)(torch.ones(2, 3, device=device)), device)
    require_residency(
        nn.Bilinear(3, 4, 5, device=device)(
            torch.ones(2, 3, device=device), torch.ones(2, 4, device=device)
        ),
        device,
    )

    x8 = torch.ones(3, 2, 8, device=device)
    y_enc = nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, dropout=0.0, device=device)(x8)
    y_dec = nn.TransformerDecoderLayer(8, 2, dim_feedforward=16, dropout=0.0, device=device)(x8, x8)
    y_tf = nn.Transformer(8, 2, 1, 1, dim_feedforward=16, dropout=0.0, device=device)(x8, x8)
    for y in (y_enc, y_dec, y_tf):
        require_residency(y, device)
        assert tuple(y.shape) == (3, 2, 8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", (1, 2, 3))
def test_instance_norm_rejects_spatial_size_one_when_using_input_stats(device, dim):
    device = require_physical_device(device)
    cls = getattr(nn, f"InstanceNorm{dim}d")

    for track in (False, True):
        for affine in (False, True):
            for train_mode in (True, False):
                for batched in (True, False):
                    shape = ((2, 3) if batched else (3,)) + (1,) * dim
                    mod = cls(3, affine=affine, track_running_stats=track, device=device)
                    mod.train(train_mode)
                    x = torch.linspace(-1.0, 1.0, steps=torch.Size(shape).numel(), device=device).reshape(shape)
                    if track and not train_mode:
                        out = mod(x)
                        require_residency(out, device)
                        assert tuple(out.shape) == shape
                    else:
                        expected_dims = list(shape if batched else (1,) + shape)
                        with pytest.raises(
                            ValueError,
                            match=(
                                r"Expected more than 1 spatial element when training, "
                                rf"got input size torch\.Size\(\[{', '.join(map(str, expected_dims))}\]\)"
                            ),
                        ):
                            mod(x)
                        if track:
                            assert torch.equal(mod.running_mean, torch.zeros(3, device=device))
                            assert torch.equal(mod.running_var, torch.ones(3, device=device))

    spatial2_shape = (2, 3) + (2,) * dim
    tracked = cls(3, affine=True, track_running_stats=True, device=device)
    x_ok = torch.linspace(-1.0, 1.0, steps=torch.Size(spatial2_shape).numel(), device=device).reshape(spatial2_shape)
    tracked.train()
    y_train = tracked(x_ok)
    require_residency(y_train, device)
    assert not torch.equal(tracked.running_var, torch.ones(3, device=device))
    tracked.eval()
    y_eval = tracked(torch.ones((2, 3) + (1,) * dim, device=device))
    require_residency(y_eval, device)


@pytest.mark.parametrize("device", DEVICES)
def test_multihead_attention_validates_mask_dtypes_by_need_weights(device):
    device = require_physical_device(device)
    m32 = nn.MultiheadAttention(4, 2, dropout=0.0, device=device, dtype=torch.float32).eval()
    m16 = nn.MultiheadAttention(4, 2, dropout=0.0, device=device, dtype=torch.float16).eval()
    m64 = nn.MultiheadAttention(4, 2, dropout=0.0, device=device, dtype=torch.float64).eval()

    q32 = torch.linspace(-0.5, 0.5, steps=24, device=device, dtype=torch.float32).reshape(3, 2, 4)
    k32 = torch.linspace(-0.4, 0.6, steps=32, device=device, dtype=torch.float32).reshape(4, 2, 4)
    v32 = torch.linspace(-0.3, 0.7, steps=32, device=device, dtype=torch.float32).reshape(4, 2, 4)
    q16, k16, v16 = q32.half(), k32.half(), v32.half()
    q64, k64, v64 = q32.double(), k32.double(), v32.double()

    mask64 = torch.zeros(3, 4, device=device, dtype=torch.float64)
    mask32 = torch.zeros(3, 4, device=device, dtype=torch.float32)
    mask16 = torch.zeros(3, 4, device=device, dtype=torch.float16)
    mask_bool = torch.zeros(3, 4, device=device, dtype=torch.bool)
    kpm64 = torch.zeros(2, 4, device=device, dtype=torch.float64)
    kpm32 = torch.zeros(2, 4, device=device, dtype=torch.float32)
    kpm16 = torch.zeros(2, 4, device=device, dtype=torch.float16)
    kpm_bool = torch.zeros(2, 4, device=device, dtype=torch.bool)

    invalid_need_weights = (
        (lambda: m32(q32, k32, v32, attn_mask=mask64), "input double, batch1: float, batch2: float"),
        (lambda: m32(q32, k32, v32, key_padding_mask=kpm64), "input double, batch1: float, batch2: float"),
        (lambda: m32(q32, k32, v32, attn_mask=mask16), "input c10::Half, batch1: float, batch2: float"),
        (lambda: m32(q32, k32, v32, key_padding_mask=kpm16), "input c10::Half, batch1: float, batch2: float"),
        (lambda: m32(q32, k32, v32, attn_mask=mask_bool, key_padding_mask=kpm64), "input double, batch1: float, batch2: float"),
        (lambda: m32(q32, k32, v32, attn_mask=mask64, key_padding_mask=kpm_bool), "input double, batch1: float, batch2: float"),
        (lambda: m16(q16, k16, v16, attn_mask=mask32), "input float, batch1: c10::Half, batch2: c10::Half"),
        (lambda: m64(q64, k64, v64, attn_mask=mask32), "input float, batch1: double, batch2: double"),
    )
    for fn, expected in invalid_need_weights:
        with pytest.raises(RuntimeError, match=expected):
            fn()

    with pytest.raises(RuntimeError):
        m32(q32, k32, v32, attn_mask=mask64, need_weights=False)
    with pytest.raises(RuntimeError):
        m32(q32, k32, v32, key_padding_mask=kpm64, need_weights=False)

    out16, w16 = m16(q16, k16, v16, attn_mask=mask32, need_weights=False)
    require_residency(out16, device)
    assert out16.dtype == torch.float16 and w16 is None

    out64, w64 = m64(q64, k64, v64, attn_mask=mask32, need_weights=False)
    require_residency(out64, device)
    assert out64.dtype == torch.float64 and w64 is None

    for mod, q, k, v, am, kpm, dt in (
        (m32, q32, k32, v32, mask32, kpm32, torch.float32),
        (m32, q32, k32, v32, mask_bool, kpm_bool, torch.float32),
        (m16, q16, k16, v16, mask16, None, torch.float16),
        (m64, q64, k64, v64, mask64, None, torch.float64),
    ):
        out, weights = mod(q, k, v, attn_mask=am, key_padding_mask=kpm, need_weights=True)
        require_residency(out, device)
        require_residency(weights, device)
        assert out.dtype == dt and weights.dtype == dt


@pytest.mark.parametrize("device", DEVICES)
def test_transformer_containers_forward_causal_hints(device):
    device = require_physical_device(device)
    enc_layer = nn.TransformerEncoderLayer(4, 2, dim_feedforward=8, dropout=0.0, device=device).eval()
    dec_layer = nn.TransformerDecoderLayer(4, 2, dim_feedforward=8, dropout=0.0, device=device).eval()
    enc = nn.TransformerEncoder(enc_layer, 2).eval()
    dec = nn.TransformerDecoder(dec_layer, 2).eval()
    tf = nn.Transformer(4, 2, 1, 1, dim_feedforward=8, dropout=0.0, device=device).eval()

    src = torch.linspace(-0.5, 0.5, steps=24, device=device).reshape(3, 2, 4)
    tgt = torch.linspace(-0.4, 0.6, steps=24, device=device).reshape(3, 2, 4)
    mem = torch.linspace(-0.3, 0.7, steps=40, device=device).reshape(5, 2, 4)

    for call in (
        lambda: enc(src, is_causal=True),
        lambda: dec(tgt, mem, tgt_is_causal=True),
        lambda: dec(tgt, mem, memory_is_causal=True),
        lambda: tf(src, tgt, src_is_causal=True),
        lambda: tf(src, tgt, tgt_is_causal=True),
        lambda: tf(src, tgt, memory_is_causal=True),
    ):
        with pytest.raises(RuntimeError, match="Need attn_mask if specifying the is_causal hint"):
            call()

    causal = nn.Transformer.generate_square_subsequent_mask(3, device=device)
    assert torch.allclose(enc(src, mask=causal, is_causal=True), enc(src, mask=causal), atol=1e-6)
    assert torch.allclose(dec(tgt, mem, tgt_mask=causal, tgt_is_causal=True), dec(tgt, mem, tgt_mask=causal), atol=1e-6)
    assert torch.allclose(tf(src, tgt, tgt_mask=causal, tgt_is_causal=True), tf(src, tgt, tgt_mask=causal), atol=1e-6)
    assert torch.allclose(enc(src, is_causal=False), enc(src), atol=1e-6)
    assert torch.allclose(dec(tgt, mem, tgt_is_causal=False), dec(tgt, mem), atol=1e-6)
    assert torch.allclose(tf(src, tgt, src_is_causal=False, tgt_is_causal=False), tf(src, tgt), atol=1e-6)
