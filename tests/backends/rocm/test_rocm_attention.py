"""ROCm attention, SDPA math/causal/GQA, gated delta, and MIOpen RNN tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_attention_rows.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import override_kernel
from jittor.backends.rocm.kernels import attention_rows as hip_rows
from jittor.nn.functional.attention import _attention_probabilities, _product

DOMAIN = 'nn.math_attention.training'


@pytest.mark.parametrize('causal', [False, True])
def test_attention_rows_edge_values_and_bounds(causal):
    rng = np.random.default_rng(187)
    # Non-power-of-two key and query widths include partially filled blocks.
    raw = rng.normal(size=(2,4,133,8)).astype('float32')
    bk = rng.uniform(.5,1.5,size=(2,4,129,8)).astype('float32')
    raw[...,3,:] = -np.inf
    raw[...,4,:] = +np.inf
    raw[...,5,:1] = np.nan
    bk[...,85,:1] = np.nan
    with jt.no_grad():
        q,k = jt.array(raw),jt.array(bk)
        assert hip_rows.supported(q,k,k,is_causal=causal,scale=1.)
        ref = _product(_attention_probabilities(q,k,None,causal,1.),jt.ones_like(k))
        out = hip_rows._compute(q,k,jt.ones_like(k),None,causal)[0]
        out.sync(); assert out.location() == 'device'
        a,b = out.numpy(),ref.numpy()
        np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
        np.testing.assert_array_equal(np.isposinf(a),np.isposinf(b))
        np.testing.assert_array_equal(np.isneginf(a),np.isneginf(b))
        np.testing.assert_allclose(a,b,atol=2e-6,rtol=2e-5,equal_nan=True)
        if causal:
            np.testing.assert_array_equal(a[...,3,:],0.)
        assert hip_rows.supported(q.float16(),k,k,scale=1.)
        assert not hip_rows.supported(q.float16(),k.bfloat16(),k,scale=1.)
        assert not hip_rows.supported(q[:1,:1],k[:1,:1],k[:1,:1],scale=1.)
        assert not hip_rows.supported(q,k,k,scale=1.,attn_mask=jt.ones((1,129)))
        long_k=jt.empty((2,4,4097,8))
        assert not hip_rows.supported(q,long_k,long_k,scale=1.)


@pytest.mark.parametrize('causal,scale',[(True,.25),(False,-2.25)])
def test_strict_attention_first_and_higher_gradients(causal,scale):
    rng=np.random.default_rng(346)
    shapes=[(2,4,128,8),(2,4,129,8),(2,4,129,11),(2,4,128,11)]
    inputs=[rng.normal(size=s).astype('float32')*.4 for s in shapes]
    directions=[rng.normal(size=s).astype('float32') for s in shapes[:3]]
    def values(enabled):
        q,k,v,dy=[jt.array(x) for x in inputs]
        calls=[]
        def wrapped(*args,**kwargs):
            calls.append(True)
            return hip_rows.training(*args,**kwargs) if enabled else None
        with override_kernel(DOMAIN,'rocm',wrapped,supports=hip_rows.supported):
            y=jt.nn.scaled_dot_product_attention(q,k,v,is_causal=causal,scale=scale)
            g=jt.grad((y*dy).sum(),[q,k,v],retain_graph=True)
            h=jt.grad(sum((s*jt.array(t)).sum() for s,t in zip(g,directions)),[q,k,v,dy])
        assert calls==[True]
        got=[y,*g,*h];jt.sync(got);assert all(x.location()=='device' for x in got)
        return [x.numpy().copy() for x in got]
    for x,y in zip(values(True),values(False)):
        np.testing.assert_allclose(x,y,rtol=3e-4,atol=1e-5)


def test_additive_mask_gradient_and_fully_masked_row_stay_on_generic_owner():
    rng=np.random.default_rng(264)
    q,k,v=[jt.array(rng.normal(size=(2,4,128,8)).astype('float32')*.2) for _ in range(3)]
    db=np.zeros((1,1,128,128),np.float32);db[...,0,:]=-np.inf
    bias=jt.array(db)
    def forbidden(*args,**kwargs):
        raise AssertionError('training provider admitted an explicit additive mask')
    with override_kernel(DOMAIN,'rocm',forbidden,supports=hip_rows.supported):
        y=jt.nn.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        out=jt.grad(y.sum(),[q,k,v,bias]);jt.sync([y,*out])
    assert tuple(out[3].shape)==tuple(bias.shape) and all(x.location()=='device' for x in out)
    np.testing.assert_array_equal(y.numpy()[...,0,:],0.)
    np.testing.assert_array_equal(out[3].numpy()[...,0,:],0.)
    assert np.any(out[3].numpy()[...,1:,:]!=0.)


@pytest.mark.parametrize('causal', [True, False])
def test_training_score_products_match_independent_fp64_vjp(causal):
    rng=np.random.default_rng(942)
    shapes=[(2,4,128,16),(2,4,137,16),(2,4,137,13),(2,4,128,13)]
    raw=[rng.normal(size=s).astype('float32')*.3 for s in shapes]
    q,k,v,dy=[jt.array(a) for a in raw]
    y=jt.nn.scaled_dot_product_attention(q,k,v,is_causal=causal,scale=-.5)
    grads=jt.grad((y*dy).sum(),[q,k,v]);jt.sync([y,*grads])
    q,k,v,dy=[a.astype('float64') for a in raw]
    scores=(-.5*q)@k.swapaxes(-1,-2)
    if causal:
        scores=np.where(np.arange(137)[None,:]<=np.arange(128)[:,None],scores,-np.inf)
    exp=np.exp(scores-scores.max(-1,keepdims=True));p=exp/exp.sum(-1,keepdims=True)
    gp=dy@v.swapaxes(-1,-2);ds=p*(gp-(p*gp).sum(-1,keepdims=True))
    want=[p@v,(-.5*ds)@k,ds.swapaxes(-1,-2)@(-.5*q),p.swapaxes(-1,-2)@dy]
    for actual,expected in zip([y,*grads],want):
        assert actual.location()=='device'
        np.testing.assert_allclose(actual.numpy(),expected,atol=2e-6,rtol=2e-4)

@pytest.mark.parametrize('causal', [False, True])
def test_channel_major_score_value_products(causal):
    rng = np.random.default_rng(146)
    shapes = [(1,2,256,64), (1,2,384,64), (1,2,384,64), (1,2,256,64)]
    raw = [rng.normal(size=s).astype('float32') * .125 for s in shapes]
    with jt.enable_grad():
        q,k,v,dy = [jt.array(x) for x in raw]
        y = jt.nn.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=-.5)
        got = [y, *jt.grad((y * dy).sum(), [q,k,v])]
        jt.sync(got)
    q,k,v,dy = [x.astype('float64') for x in raw]
    logits = (-.5 * q) @ k.swapaxes(-1,-2)
    if causal:
        visible = np.arange(384)[None,:] <= np.arange(256)[:,None]
        logits = np.where(visible, logits, -np.inf)
    exp = np.exp(logits - logits.max(-1,keepdims=True))
    p = exp / exp.sum(-1,keepdims=True)
    dp = dy @ v.swapaxes(-1,-2)
    ds = p * (dp - (p * dp).sum(-1,keepdims=True))
    for actual, expected in zip(got, (p @ v, (-.5*ds) @ k,
            ds.swapaxes(-1,-2) @ (-.5*q), p.swapaxes(-1,-2) @ dy)):
        assert actual.location() == 'device' and str(actual.dtype) == 'float32'
        np.testing.assert_allclose(actual.numpy(), expected, atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize('causal', [False, True])
def test_channel_major_products_preserve_nonfinite_classification(causal):
    rng = np.random.default_rng(149)
    q,k,v,dy = [rng.normal(size=(1,2,256,64)).astype('float32') * .25 for i in range(4)]
    q[...,5,4] = np.nan
    k[...,200,1] = np.nan
    v[...,220,0] = np.inf
    dy[...,124,2] = -np.inf
    def result(enabled):
        inputs = [jt.array(x) for x in (q,k,v)]
        with override_kernel(DOMAIN,'rocm',hip_rows.training if enabled else lambda *a,**kw: None,
                             supports=hip_rows.supported):
            y = jt.nn.scaled_dot_product_attention(*inputs, is_causal=causal, scale=.25)
            values = [y, *jt.grad((y * jt.array(dy)).sum(), inputs)]
            jt.sync(values)
        assert all(x.location() == 'device' for x in values)
        return [x.numpy() for x in values]
    for a,b in zip(result(True),result(False)):
        np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
        np.testing.assert_array_equal(np.isposinf(a),np.isposinf(b))
        np.testing.assert_array_equal(np.isneginf(a),np.isneginf(b))
        finite = np.isfinite(a)
        np.testing.assert_allclose(a[finite],b[finite],atol=2e-6,rtol=2e-4)


@pytest.mark.parametrize('dtype,geometry,causal,scale',[
    ('bfloat16',(2,3,137,173,64,65),False,.125),
    # Aligned channel-major GEMM: transpose the FP32 result directly into
    # narrow output, retaining the same single rounding as the strict path.
    ('bfloat16',(1,3,256,384,64,64),True,.125),
    ('float16',(1,3,256,384,64,64),False,.125),
    ('float16',(1,4,193,177,128,127),True,-2.25),
    ('bfloat16',(1,4,193,177,17,19),True,0.),
])
def test_packed_narrow_rows_preserve_fp32_products(dtype,geometry,causal,scale):
    # Interleaved heads, nonzero offset, a non-unit channel stride, odd
    # sequence/value dimensions and independent Q/K/V storage all coexist.
    rng=np.random.default_rng(882)
    b,h,lq,lk,d,vd=geometry
    def operand(length,channels):
        source=jt.array(rng.normal(size=(b,length,h,2*channels+1)).astype('float32')*.25).cast(dtype)
        return source.transpose((0,2,1,3))[...,1::2]
    q,k,v,dout=operand(lq,d),operand(lk,d),operand(lk,vd),operand(lq,vd)
    with jt.no_grad():
        assert hip_rows.supported(q,k,v,scale=scale,is_causal=causal)
        assert not q._storage_is_contiguous()
        a,bk,qs,ks=hip_rows._operands(q,k,scale)
        ref=hip_rows._compute(a,bk,v.float32(),None,causal)[0]
        pdq,pdk,pdv=hip_rows._compute(a,bk,v.float32(),dout.float32(),causal)
        wide=[ref,pdq*qs,pdk if ks==1. else pdk*ks,pdv]
        expected=[x.cast(dtype) for x in wide]
        packed=[hip_rows._packed_compute(q,k,v,None,causal,scale)[0],
                *hip_rows._packed_compute(q,k,v,dout,causal,scale)]
        jt.sync(packed+expected)
        for got,want in zip(packed,expected):
            assert str(got.dtype)==dtype and got.location()=='device'
            np.testing.assert_allclose(got.float32().numpy(),want.float32().numpy(),
                                       atol=2e-5,rtol=2e-3)
        # Independent FP64 formula from already-rounded storage. Q/K scale is
        # rounded to float32 first, exactly as the production opmath path.
        q64,k64,v64,dy64=[x.float32().numpy().astype('float64') for x in (q,k,v,dout)]
        aq=(q64*np.float32(qs)).astype('float32').astype('float64')
        bk=(k64*np.float32(ks)).astype('float32').astype('float64')
        logits=aq@bk.swapaxes(-1,-2)
        if causal: logits=np.where(np.arange(lk)[None,:]<=np.arange(lq)[:,None],logits,-np.inf)
        exp=np.exp(logits-logits.max(-1,keepdims=True));prob=exp/exp.sum(-1,keepdims=True)
        dp=dy64@v64.swapaxes(-1,-2);ds=prob*(dp-(prob*dp).sum(-1,keepdims=True))
        independent=(prob@v64,(ds@bk)*np.float32(qs),
                     (ds.swapaxes(-1,-2)@aq)*np.float32(ks),prob.swapaxes(-1,-2)@dy64)
        for unrounded,got,want in zip(wide,packed,independent):
            # Check opmath separately from narrowing. Independent FP64 can
            # differ from valid FP32 by <4e-8 around a BF16 rounding midpoint,
            # landing on the opposite storage value. Bound the continuous
            # error by the established FP32 tolerance plus half a storage ULP.
            np.testing.assert_allclose(unrounded.numpy(),want,atol=2e-6,rtol=2e-4)
            actual=got.float32().numpy().astype('float64')
            mantissa,min_exp=(7,-126) if dtype=='bfloat16' else (10,-14)
            magnitude=np.maximum(np.maximum(np.abs(actual),np.abs(want)),np.ldexp(1.,min_exp))
            spacing=np.exp2(np.floor(np.log2(magnitude))-mantissa)
            assert np.all(np.abs(actual-want)<=2e-6+2e-4*np.abs(want)+spacing*.5)


@pytest.mark.parametrize('raw_views',[False,True])
def test_narrow_training_hvp_recomputes_unpacked_fp32_formula(raw_views,monkeypatch):
    monkeypatch.setattr(hip_rows,'_pack_original_views',lambda: raw_views)
    rng=np.random.default_rng(763)
    shapes=[(1,4,193,17),(1,4,177,17),(1,4,177,19),(1,4,193,19)]
    raw=[rng.normal(size=s).astype('float32')*.125 for s in shapes]
    directions=[rng.normal(size=s).astype('float32')*.25 for s in shapes[:3]]
    def result(enabled):
        q,k,v,dout=[jt.array(x.transpose(0,2,1,3).copy()).bfloat16().transpose((0,2,1,3)) for x in raw]
        with override_kernel(DOMAIN,'rocm',hip_rows.training if enabled else lambda *a,**k:None,
                             supports=hip_rows.supported):
            out=jt.nn.scaled_dot_product_attention(q,k,v,is_causal=True,scale=-.5)
            grad=jt.grad((out*dout).sum(),[q,k,v],retain_graph=True)
            hvp=jt.grad(sum((a*jt.array(b).bfloat16()).sum() for a,b in zip(grad,directions)),[q,k,v,dout])
        vals=[out,*grad,*hvp];jt.sync(vals)
        assert all(x.location()=='device' for x in vals)
        return [x.float32().numpy() for x in vals]
    for got,want in zip(result(True),result(False)):
        np.testing.assert_allclose(got,want,atol=2e-4,rtol=1e-2)


@pytest.mark.parametrize('dtype',['bfloat16','float16'])
def test_packed_training_preserves_nonfinite_classification(dtype):
    rng=np.random.default_rng(912)
    raw=[rng.normal(size=(1,4,193,17)).astype('float32')*.125 for _ in range(4)]
    raw[0][...,2,3]=np.nan
    raw[1][...,192,4]=np.inf
    raw[2][...,190,1]=-np.inf
    raw[3][...,3,3]=np.inf
    q,k,v,dout=[jt.array(x).cast(dtype) for x in raw]
    with jt.no_grad():
        a,bk,qs,ks=hip_rows._operands(q,k,-2.25)
        og=hip_rows._compute(a,bk,v.float32(),dout.float32(),True)
        expected=[hip_rows._compute(a,bk,v.float32(),None,True)[0].cast(dtype),
                  (og[0]*qs).cast(dtype),(og[1]*ks).cast(dtype),og[2].cast(dtype)]
        packed=[hip_rows._packed_compute(q,k,v,None,True,-2.25)[0],
                *hip_rows._packed_compute(q,k,v,dout,True,-2.25)]
        jt.sync(expected+packed)
    for got,ref in zip(packed,expected):
        a,b=got.float32().numpy(),ref.float32().numpy()
        np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
        np.testing.assert_array_equal(np.isposinf(a),np.isposinf(b))
        np.testing.assert_array_equal(np.isneginf(a),np.isneginf(b))
        keep=np.isfinite(b)
        np.testing.assert_allclose(a[keep],b[keep],atol=2e-5,rtol=2e-3)


@pytest.mark.parametrize('boolean', [False, True])
def test_masked_training_preserves_the_canonical_output_and_gradient(boolean):
    rng = np.random.default_rng(442)
    shape = (1, 4, 193, 64)
    raw = [rng.normal(size=shape).astype(np.float32) * .25 for _ in range(3)]
    allowed = np.ones((1, 1, 193, 193), np.bool_)
    allowed[..., 0, :] = False
    allowed[..., 1:, 1::2] = False
    mask = jt.array(allowed if boolean else np.where(allowed, 0., -np.inf).astype(np.float32))

    def calculate(native):
        q, k, v = [jt.array(x).bfloat16() for x in raw]
        assert hip_rows.supported(q, k, v, attn_mask=mask, scale=.125) == boolean
        calls = []

        def provider(*args, **kwargs):
            calls.append(True)
            return hip_rows.training(*args, **kwargs) if native else None

        with override_kernel(DOMAIN, 'rocm', provider, supports=hip_rows.supported):
            output = jt.nn.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            gradients = jt.grad(output.float32().sum(), [q, k, v])
            values = [output, *gradients]
            jt.sync(values)
        assert calls == ([True] if boolean else [])
        assert all(x.location() == 'device' for x in values)
        return [x.float32().numpy() for x in values]

    reference = calculate(False)
    actual = calculate(True)
    for got, expected in zip(actual, reference, strict=True):
        np.testing.assert_allclose(got, expected, rtol=4e-3, atol=2e-5)
    np.testing.assert_array_equal(actual[0][..., 0, :], 0.)
    np.testing.assert_array_equal(actual[1][..., 0, :], 0.)


@pytest.mark.parametrize('keys,causal', [(128, True), (197, False)])
def test_fp32_training_wave_rows_keep_mask_and_partial_block(keys, causal):
    # One tile with >3072 rows, neither the number of rows nor (in one
    # case) the key width divisible by the wave-row launch geometry.
    rng = np.random.default_rng(742)
    shape = (1, 13, 241, 16)
    raw = [rng.normal(size=s).astype(np.float32) * .25 for s in
           (shape, (1, 13, keys, 16), (1, 13, keys, 16), shape)]
    mask = rng.random((1, 1, 241, keys)) > .25
    mask[..., 7, :] = False
    mask[..., 0, 0] = True
    q, k, v, dout = [jt.array(x) for x in raw]
    keep = jt.array(mask)
    with jt.no_grad():
        scale = .25
        result = [hip_rows._packed_compute(q, k, v, None, causal, scale, keep)[0],
                  *hip_rows._packed_compute(q, k, v, dout, causal, scale, keep)]
        jt.sync(result)
        assert all(t.location() == 'device' for t in result)
    a, b, v, dy = [x.astype(np.float64) for x in raw]
    valid = mask & (np.arange(keys) <= np.arange(shape[2])[:, None]) if causal else mask
    score = np.where(valid, (scale * a) @ b.swapaxes(-1, -2), -np.inf)
    maxima = np.max(score, axis=-1, keepdims=True)
    p = np.exp(score - np.where(np.isfinite(maxima), maxima, 0))
    total = p.sum(axis=-1, keepdims=True)
    p /= np.where(total > 0, total, 1)
    dp = dy @ v.swapaxes(-1, -2)
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True))
    expected = p @ v, (ds @ b) * scale, ds.swapaxes(-1, -2) @ (scale * a), p.swapaxes(-1, -2) @ dy
    for actual, want in zip(result, expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), want, atol=2e-6, rtol=2e-4)
    np.testing.assert_array_equal(result[0].numpy()[..., 7, :], 0.)


@pytest.mark.parametrize('queries,keys,scale', [(137, 173, .125), (137, 197, -.5), (96, 256, -2.25)])
def test_short_fp32_training_rows(queries, keys, scale):
    from jittor.backends.rocm.kernels.triton_causal import _device_arch
    if _device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('gfx928 required')
    rng = np.random.default_rng(271)
    shapes = ((32,12,queries,32), (32,12,keys,32), (32,12,keys,40), (32,12,queries,40))
    raw = [rng.normal(size=s).astype(np.float32) * .25 for s in shapes]
    with jt.flag_scope(float32_matmul_precision='highest', transpose_storage_view=1):
        q,k,v,dy = [jt.array(x.transpose(0,2,1,3).copy()).transpose(0,2,1,3) for x in raw]
        assert hip_rows._short_fp32_rows(q,k,v,False,None)
        got = hip_rows.training(q,k,v,scale=scale)
        grads = jt.grad((got*dy).sum(), [q,k,v])
        jt.sync([got,*grads])
    a,b,c,g = [x.astype(np.float64) for x in raw]
    qs,ks = (scale,1.) if abs(scale)<=1 else (-np.sqrt(abs(scale)),np.sqrt(abs(scale)))
    a = (a*np.float32(qs)).astype(np.float32).astype(np.float64)
    b = (b*np.float32(ks)).astype(np.float32).astype(np.float64)
    logits = a@b.swapaxes(-1,-2)
    exp = np.exp(logits-logits.max(-1,keepdims=True))
    p = exp/exp.sum(-1,keepdims=True)
    dp = g@c.swapaxes(-1,-2)
    ds = p*(dp-(p*dp).sum(-1,keepdims=True))
    for x,y in zip([got,*grads], [p@c,(ds@b)*qs,(ds.swapaxes(-1,-2)@a)*ks,p.swapaxes(-1,-2)@g]):
        assert x.location() == 'device'
        np.testing.assert_allclose(x.numpy(),y,rtol=2e-4,atol=2e-6)


@pytest.mark.parametrize('width', [1, 3, 64, 197, 251, 252, 256])
@pytest.mark.parametrize('offset', [0, 1])
def test_short_fp32_training_rows_edge_values(width, offset):
    from jittor.backends.rocm.kernels.triton_causal import _device_arch
    if _device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('gfx928 required')
    rng = np.random.default_rng(272)
    scores = rng.normal(size=(9, width)).astype(np.float32)
    scores[0] = -np.inf
    scores[1, 0] = np.nan
    scores[2, -1] = -np.inf
    dp = rng.normal(size=scores.shape).astype(np.float32)
    # The offset view exercises the scalar fallback even for complete packs.
    def view(a):
        flat = jt.array(np.concatenate([np.zeros(offset, np.float32), a.ravel()]))
        return flat[offset:].reshape(a.shape)
    with jt.no_grad():
        x, g = view(scores), view(dp)
        p = hip_rows._short_row(x)
        ds = hip_rows._short_row(g, p)
        jt.sync([p, ds])
        assert p.location() == ds.location() == 'device'
        # Safe SDPA softmax: fully -inf rows are zero; NaNs propagate.
        # Reference the PyTorch safe-softmax formula.
        with np.errstate(invalid='ignore', divide='ignore'):
            exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
            ref = exp / exp.sum(axis=-1, keepdims=True)
            ref[np.isneginf(scores).all(axis=-1)] = 0.
            grad = ref * (dp - (ref * dp).sum(axis=-1, keepdims=True))
        np.testing.assert_allclose(p.numpy(), ref, rtol=2e-6, atol=2e-7, equal_nan=True)
        np.testing.assert_allclose(ds.numpy(), grad, rtol=2e-5, atol=2e-7, equal_nan=True)


def test_short_fp32_training_rows_graph_replay():
    from jittor.backends.rocm.kernels.triton_causal import _device_arch
    if _device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('gfx928 required')
    def step(q,k,v,dy):
        y = jt.nn.scaled_dot_product_attention(q,k,v,scale=.125)
        return [y,*jt.grad((y*dy).sum(),[q,k,v])]
    with jt.flag_scope(float32_matmul_precision='highest', auto_graph_replay=0):
        cap = jt.capture_step(step, record=True)
        try:
            # One eager call, one capture, two warm replays, then recording.
            for _ in range(5):
                args = [jt.randn((32,16,137,32)).start_grad() for _ in range(4)]
                assert hip_rows._short_fp32_rows(*args[:3], False, None)
                want = [x.numpy().copy() for x in step(*args)]
                for got, ref in zip(cap(*args), want):
                    got.sync()
                    assert got.location() == 'device'
                    np.testing.assert_allclose(got.numpy(),ref,rtol=2e-4,atol=2e-6)
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap._graph_refused
        finally:
            cap.invalidate()


# ========================================================================
# test_rocm_attention_gqa_rows.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import override_kernel
from jittor.backends.rocm.kernels import attention_rows as hip_rows
from jittor.nn.functional.attention import _scaled_dot_product_attention


_GQA_DOMAIN = 'nn.math_attention.training'


def _gqa_reference(q, k, v, dout, scale):
    """Independent FP64 VJP from the exact stored inputs."""
    ratio = q.shape[1] // k.shape[1]
    k = np.repeat(k, ratio, axis=1)
    v = np.repeat(v, ratio, axis=1)
    qs, ks = (scale, 1.) if abs(scale) <= 1 else (
        np.copysign(np.sqrt(abs(scale)), scale), np.sqrt(abs(scale)))
    a = (q * np.float32(qs)).astype('float32').astype('float64')
    b = (k * np.float32(ks)).astype('float32').astype('float64')
    scores = a @ b.swapaxes(-1, -2)
    visible = np.arange(k.shape[-2]) <= np.arange(q.shape[-2])[:, None]
    scores = np.where(visible, scores, -np.inf)
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p = exp / exp.sum(axis=-1, keepdims=True)
    dp = dout @ v.swapaxes(-1, -2)
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True))
    dk = (ds.swapaxes(-1, -2) @ a) * np.float32(ks)
    dv = p.swapaxes(-1, -2) @ dout

    def reduce_heads(grad):
        return grad.reshape(grad.shape[0], -1, ratio, *grad.shape[2:]).sum(axis=2)

    return p @ v, (ds @ b) * np.float32(qs), reduce_heads(dk), reduce_heads(dv)


def _assert_rounded(actual, want, dtype):
    # Independent FP64 may fall on either side of a storage midpoint.
    mantissa, min_exp = (7, -126) if dtype == 'bfloat16' else (10, -14)
    magnitude = np.maximum(np.maximum(np.abs(actual), np.abs(want)), np.ldexp(1., min_exp))
    spacing = np.exp2(np.floor(np.log2(magnitude)) - mantissa)
    assert np.all(np.abs(actual - want) <= 2e-6 + 2e-4 * np.abs(want) + spacing * .5)


@pytest.mark.parametrize('ratio,dim,dtype,scale', [
    (1, 64, 'bfloat16', .125),
    (2, 128, 'bfloat16', .125),
    (4, 64, 'bfloat16', -2.25),
    (2, 128, 'float16', -2.25),
])
def test_grouped_training_rows_reference_and_hvp(monkeypatch, ratio, dim, dtype, scale):
    rng = np.random.default_rng(456)
    h, lq, lk, vd = 8, 137, 131, dim - 3
    geometry = ((lq,h,dim),(lk,h//ratio,dim),(lk,h//ratio,vd),(lq,h,vd))
    raw = [rng.normal(size=(1,l,hc,2*d+1)).astype('float32') * .125 for l,hc,d in geometry]
    directions = [rng.normal(size=(1,hc,l,d)).astype('float32') * .125 for l,hc,d in geometry[:3]]
    monkeypatch.setattr(hip_rows, '_pack_original_views', lambda: True)

    def run(use_rows):
        def offer(q,k,v,**kw):
            calls.append(tuple(str(x.dtype) for x in (q,k,v)))
            return hip_rows.training(q,k,v,**kw) if use_rows else None

        q,k,v,dy = [jt.array(x).cast(dtype).transpose((0,2,1,3))[...,1::2] for x in raw]
        assert not q._storage_is_contiguous() and not dy._storage_is_contiguous()
        calls = []
        with override_kernel(_GQA_DOMAIN, 'rocm', offer, supports=hip_rows.supported):
            out = _scaled_dot_product_attention(q,k,v,enable_gqa=True,is_causal=True,
                                                scale=scale,use_fused=False)
            first = jt.grad((out * dy).sum(), [q,k,v], retain_graph=True)
            probe = sum((g * jt.array(t).cast(dtype)).sum() for g,t in zip(first,directions))
            second = jt.grad(probe, [q,k,v,dy])
        expected = (dtype, dtype, dtype) if ratio == 1 else (dtype, 'float32', 'float32')
        assert calls == [expected]
        result = [out,*first,*second]
        jt.sync(result)
        assert all(x.location() == 'device' for x in result)
        assert all(str(x.dtype) == dtype for x in result[:4])
        return ([x.float32().numpy().copy() for x in result],
                [x.float32().numpy().astype('float64') for x in (q,k,v,dy)])

    got, operands = run(True)
    generic, _ = run(False)
    for actual, want in zip(got[:4], _gqa_reference(*operands, scale)):
        _assert_rounded(actual, want, dtype)
    for actual, want in zip(got[4:], generic[4:]):
        np.testing.assert_allclose(actual, want, atol=2e-4, rtol=1e-2)


@pytest.mark.parametrize('explicit_mask', [False, True])
def test_grouped_training_rows_preserve_nonfinite_classification(monkeypatch, explicit_mask):
    rng = np.random.default_rng(886)
    lq, lk = 133, 127
    q,k,v,dy = [rng.normal(size=s).astype('float32') * .125
                for s in ((1,8,lq,64),(1,2,lk,64),(1,2,lk,32),(1,8,lq,32))]
    q[...,2,1] = np.nan
    k[:,0,-1,4] = np.nan
    v[:,1,-2,2] = np.inf
    dy[...,4,5] = np.inf
    mask = None
    if explicit_mask:
        additive = np.zeros((1,1,lq,lk), np.float32)
        additive[...,0,:] = -np.inf
        additive[...,12,20] = np.nan
        mask = jt.array(additive)
    monkeypatch.setattr(hip_rows, '_pack_original_views', lambda: True)

    def run(use_rows):
        def offer(*args,**kwargs):
            calls.append(True)
            return hip_rows.training(*args,**kwargs) if use_rows else None

        a,b,c,g = [jt.array(x).bfloat16() for x in (q,k,v,dy)]
        calls = []
        with override_kernel(_GQA_DOMAIN, 'rocm', offer, supports=hip_rows.supported):
            out = _scaled_dot_product_attention(a,b,c,attn_mask=mask,
                enable_gqa=True,is_causal=not explicit_mask,use_fused=False)
            grad = jt.grad((out * g).sum(), [a,b,c])
        assert calls == ([] if explicit_mask else [True])
        jt.sync([out,*grad])
        return [x.float32().numpy() for x in (out,*grad)]

    for actual, want in zip(run(True), run(False)):
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(want))
        np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(want))
        np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(want))
        keep = np.isfinite(want)
        np.testing.assert_allclose(actual[keep], want[keep], atol=2e-5, rtol=2e-3)


# ========================================================================
# test_rocm_large_attention_rows.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import override_kernel
from jittor.backends.rocm.kernels import attention_rows




@pytest.mark.parametrize('causal', [False, True])
def test_large_training_score_and_operand_tile(causal):
    rng = np.random.default_rng(41)
    # Large independent batch geometry with a partial native tile at the end.
    # Both old limits are crossed, even though one scoring tile stays bounded.
    batch, heads, queries, keys, channels = 34, 12, 205, 217, 57
    qkv = [jt.array(rng.standard_normal((batch, length, heads, channels), dtype=np.float32) * .2)
           .permute(0, 2, 1, 3) for length in (queries, keys, keys)]
    dy = jt.array(rng.standard_normal((batch, heads, queries, channels), dtype=np.float32)).stop_grad()
    assert attention_rows.supported(*qkv, is_causal=causal, scale=-.5)
    calls = []

    def trace(*args, **kwargs):
        calls.append(True)
        return attention_rows.training(*args, **kwargs)

    def calculate(use_rows):
        provider = trace if use_rows else lambda *_a, **_kw: None
        with override_kernel('nn.math_attention.training', 'rocm', provider,
                             supports=attention_rows.supported):
            output = jt.nn.scaled_dot_product_attention(*qkv, is_causal=causal, scale=-.5)
            gradients = jt.grad((output * dy).sum(), qkv)
        values = [output, *gradients]
        jt.sync(values)
        jt.sync_all(True)
        assert all(x.location() == 'device' and jt.core.dispatch_context([x])[0] == 'rocm' for x in values)
        return values

    want = calculate(False)
    got = calculate(True)
    assert calls == [True]
    for actual, expected in zip(got, want, strict=True):
        absolute = (actual - expected).abs()
        assert (absolute > 2e-6 + expected.abs() * 2e-4).any().item() == 0


def test_long_unmasked_fp32_training_tiles_keep_cross_head_vjp():
    rng = np.random.default_rng(412)
    q, k, v, dy = [jt.array(rng.standard_normal(s, dtype=np.float32) * .2)
                   for s in ((2, 2049, 2, 5), (2, 2053, 2, 5),
                             (2, 2053, 2, 7), (2, 2049, 2, 7))]
    q, k, v, dy = [x.permute(0, 2, 1, 3) for x in (q, k, v, dy)]
    calls = []

    def choose(*args, **kwargs):
        calls.append(True)
        return attention_rows.training(*args, **kwargs)

    def evaluate(provider):
        with override_kernel('nn.math_attention.training', 'rocm', provider,
                             supports=attention_rows.supported):
            output = jt.nn.scaled_dot_product_attention(q, k, v, scale=-.5)
            values = [output, *jt.grad((output * dy).sum(), [q, k, v])]
        jt.sync(values)
        jt.sync_all(True)
        assert all(jt.core.dispatch_context([x])[0] == 'rocm' for x in values)
        return [x.numpy().copy() for x in values]

    assert attention_rows._query_tile_count(q, k, v, -.5) == 2
    assert not attention_rows.supported(q, k, v, scale=-.5, is_causal=True)
    assert not attention_rows.supported(q, k, v, scale=-.5, attn_mask=jt.ones((1, 2053), dtype='bool'))
    assert not attention_rows.supported(q, k, v, scale=1.125)
    expect = evaluate(lambda *_args, **_kwargs: None)
    got = evaluate(choose)
    assert calls == [True]
    for x, y in zip(got, expect, strict=True):
        np.testing.assert_allclose(x, y, atol=4e-6, rtol=4e-4)


def test_tiled_training_attention_second_derivative_accumulates_all_rows(monkeypatch):
    rng = np.random.default_rng(987)
    raw = [rng.standard_normal(s, dtype=np.float32) * .2
           for s in ((2, 2, 513, 5), (2, 2, 263, 5), (2, 2, 263, 7), (2, 2, 513, 7))]
    directions = [jt.array(rng.standard_normal(a.shape, dtype=np.float32)).stop_grad() for a in raw[:3]]
    monkeypatch.setattr(attention_rows, '_SCORE_TILE_ELEMENTS', 384 * 263)

    def evaluate(implementation):
        q, k, v, dy = [jt.array(a) for a in raw]
        assert attention_rows._query_tile_count(q, k, v, .5) == 2
        with override_kernel('nn.math_attention.training', 'rocm', implementation,
                             supports=attention_rows.supported):
            output = jt.nn.scaled_dot_product_attention(q, k, v, scale=.5)
            first = jt.grad((output * dy).sum(), [q, k, v], retain_graph=True)
            objective = sum((d * g).sum() for d, g in zip(directions, first, strict=True))
            second = jt.grad(objective, [q, k, v, dy])
        jt.sync(second)
        assert all(jt.core.dispatch_context([x])[0] == 'rocm' for x in second)
        return [x.numpy().copy() for x in second]

    expected = evaluate(lambda *_args, **_kwargs: None)
    got = evaluate(attention_rows.training)
    for x, y in zip(got, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=5e-6, rtol=5e-4)


# ========================================================================
# test_rocm_sdpa_math.py
# ========================================================================

import importlib
import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import select_kernel, override_kernel

attention = importlib.import_module("jittor.nn.functional.attention")
_SDPA_MATH_DOMAIN = "nn.math_attention.inference"


def _np(t):
    return t.float32().numpy().copy()


def _round(value, dtype):
    value = value.astype(np.float32)
    if dtype == "float16":
        return value.astype(np.float16).astype(np.float32)
    if dtype == "bfloat16":
        bits = value.view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
    return value


def _sdpa_oracle(q, k, v, scale, mask, dtype, causal=False):
    # Use the *original quantized* values and the same balanced pre-GEMM
    # scale rounding; all products and softmax are independent FP64 math.
    qs, ks = (scale, 1.) if abs(scale) <= 1. else (np.copysign(np.sqrt(abs(scale)), scale), np.sqrt(abs(scale)))
    q = (q * np.float32(qs)).astype(np.float64)
    k = (k * np.float32(ks)).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        s = q @ k.swapaxes(-1,-2)
        valid = True
        if causal:
            s = np.where(np.triu(np.ones(s.shape[-2:], dtype=bool), 1),
                         np.float64(np.float32(-1e30)), s)
        if mask is not None:
            s = s + mask
            valid = ~np.isneginf(mask).all(-1, keepdims=True)
            s = np.where(valid, s, 0)
        e = np.exp(s-s.max(-1,keepdims=True))
        p = np.where(valid, e/e.sum(-1,keepdims=True), 0)
        return _round(p @ v.astype(np.float64), dtype)


def _materialize_and_check(t):
    t.sync()
    assert t.location() == "device" and jt.core.dispatch_context([t])[0] == "rocm"
    assert not t.requires_grad
    return _np(t)


def _run(tensors, dtype, scale=None, mask=None, causal=False):
    q,k,v=tensors
    assert hasattr(get_library_ops("hipblas"), "hipblas_sdpa_math")
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, amp_reg=jt.amp_flags.disabled):
        inputs = [_np(t) for t in tensors]
        mask_value = None if mask is None else _np(mask)
        selected = select_kernel(_SDPA_MATH_DOMAIN,q,k,v,attn_mask=mask,scale=scale,is_causal=causal)
        assert selected is not None and selected.__name__ == "_sdpa_math_inference"
        out = attention.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=scale,is_causal=causal)
        actual = _materialize_and_check(out)
        assert str(out.dtype) == dtype and tuple(out.shape) == tuple(q.shape[:-1])+(int(v.shape[-1]),)
        effective_scale = 1./np.sqrt(int(q.shape[-1])) if scale is None else scale
        # Same runtime and same numerical precision; turn off *only* the new
        # provider to evaluate the previous composite implementation.
        with override_kernel(_SDPA_MATH_DOMAIN,"rocm",None):
            old = _materialize_and_check(attention.scaled_dot_product_attention(
                q,k,v,attn_mask=mask,scale=scale,is_causal=causal))
        external = _sdpa_oracle(*inputs,effective_scale,mask_value,dtype,causal)
        tolerance = {"float32": (2e-5,3e-6), "float16": (0.002,0.002), "bfloat16": (0.008,0.004)}[dtype]
        for ref in (old, external):
            np.testing.assert_allclose(actual,ref,rtol=tolerance[0],atol=tolerance[1],equal_nan=True)
        for original,t in zip(inputs,tensors):
            np.testing.assert_array_equal(_np(t),original)
        if mask is not None:
            np.testing.assert_array_equal(_np(mask),mask_value)
        return actual


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("masked", [False, True])
def test_rectangular_math_sdpa_nonuniform_value_width_and_broadcast(dtype,masked):
    rng=np.random.default_rng(313)
    shapes=((2,3,5,7),(2,3,33,7),(2,3,33,11))
    tensors=[jt.array(rng.normal(size=s).astype("float32")).cast(dtype) for s in shapes]
    bias=None
    if masked:
        raw=rng.normal(size=(2,1,5,33)).astype("float32")*.3
        raw[...,1,:]=-np.inf
        raw[...,2,2:]=-np.inf
        bias=jt.array(raw).cast(dtype)
    out=_run(tensors,dtype,mask=bias)
    if masked:
        np.testing.assert_array_equal(out[...,1,:],0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("masked", [False, True])
def test_packed_transpose_qkv_layout_and_swin_relative_bias(dtype, masked):
    rng=np.random.default_rng(314)
    raw=rng.normal(size=(2,49,3,3,8)).astype("float32")
    base=jt.array(raw).cast(dtype)
    saved=_np(base)
    packed=base.permute(2,0,3,1,4)
    tensors=[packed[i] for i in range(3)]
    bias=jt.array(rng.normal(0,.1,(1,3,49,49)).astype("float32")) if masked else None
    _run(tensors,dtype,mask=bias)
    np.testing.assert_array_equal(_np(base),saved)


@pytest.mark.parametrize("width", [1, 96, 97, 129, 197, 256, 257, 1101, 8192])
def test_softmax_width_boundaries(width):
    rng=np.random.default_rng(315)
    tensors=[jt.array(rng.normal(size=s).astype("float32")) for s in
             ((1,2,3,8),(1,2,width,8),(1,2,width,4))]
    _run(tensors,"float32")


@pytest.mark.parametrize("scale", [0., -0.75, 1., 2.])
def test_explicit_scales(scale):
    rng=np.random.default_rng(316)
    _run([jt.array(rng.normal(size=(1,1,3,4)).astype("float32")) for _ in range(3)],
         "float32",scale=scale)


@pytest.mark.parametrize("scale,answer", [(1e20,2.),(-1e20,1.)])
def test_balanced_scale_avoids_fp32_pre_gemm_overflow(scale,answer):
    with jt.no_grad():
        q=jt.array([[[[1e20]]]]).float32()
        k=jt.array([[[[1e-20],[2e-20]]]]).float32()
        v=jt.array([[[[1.],[2.]]]]).float32()
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,scale=scale) is not None
        actual=_materialize_and_check(attention.scaled_dot_product_attention(q,k,v,scale=scale))
        np.testing.assert_array_equal(actual,[[[[answer]]]])


def test_mask_nonfinite_rows_and_no_mask_score_overflow():
    q=jt.ones((1,1,4,2)); k=jt.ones((1,1,3,2)); v=jt.ones((1,1,3,2))
    raw=np.array([[[[-np.inf,-np.inf,-np.inf], [0,-np.inf,0],
                    [np.inf,0,1], [np.nan,0,1]]]],dtype=np.float32)
    out=_run((q,k,v),"float32",mask=jt.array(raw))
    np.testing.assert_array_equal(out[0,0,0],0.)
    np.testing.assert_allclose(out[0,0,1],1.)
    assert np.isnan(out[0,0,2:]).all()
    # No mask: an all -inf SCORE row is not a deliberately masked row.
    # Use finite operands whose FP32 product overflows, not an Inf input
    # which can trigger SDK-specific nonfinite GEMM behavior.
    q=jt.full((1,1,1,2),-1e30,dtype="float32"); k=jt.full((1,1,3,2),1e30,dtype="float32"); v=jt.ones((1,1,3,2))
    with jt.no_grad():
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,scale=1.) is not None
        actual=_materialize_and_check(attention.scaled_dot_product_attention(q,k,v,scale=1.))
        with override_kernel(_SDPA_MATH_DOMAIN,"rocm",None):
            expected=_materialize_and_check(attention.scaled_dot_product_attention(q,k,v,scale=1.))
        assert np.isnan(actual).all()
        np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))


def test_declines_gradient_training_dropout_causal_mask_and_oversized_geometry():
    q,k,v=[jt.randn((1,2,3,4)) for _ in range(3)]
    with jt.flag_scope(no_grad=0):
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v) is None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,is_causal=True) is None
        y=attention.scaled_dot_product_attention(q,k,v)
        for g in jt.grad(y.sum(),[q,k,v]):
            g.sync()
            assert g.location()=="device" and np.isfinite(g.numpy()).all()
    with jt.no_grad():
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v) is not None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,is_causal=True) is not None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,is_causal=True,attn_mask=jt.ones((1,1,3,3))) is None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k[:,:,:2],v[:,:,:2],is_causal=True) is None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,dropout_p=0.1) is None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,dropout_p=0.1,is_causal=True) is None
        keep_mask = jt.ones((1,1,3,3),dtype="bool")
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,attn_mask=keep_mask) is not None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,is_causal=True,attn_mask=keep_mask) is None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,attn_mask=jt.ones((3,3))) is None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,scale=float('inf')) is None
        with jt.flag_scope(amp_reg=jt.amp_flags.prefer16):
            assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v) is None
            assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,is_causal=True) is None
        wide=jt.empty((1,1,8193,4))
        assert select_kernel(_SDPA_MATH_DOMAIN,q[:,:1],wide,wide) is None
        large=jt.empty((1,64,4096,8))  # >256 MiB of scores, no materialization
        assert select_kernel(_SDPA_MATH_DOMAIN,large,large,large) is None
        # Explicit GQA never routes expanded shared heads into this provider.
        grouped=jt.randn((1,1,3,4))
        from unittest import mock
        from jittor.backends.rocm.kernels import sdpa_math
        with mock.patch.object(sdpa_math,"inference",side_effect=AssertionError("GQA provider reached")):
            y=attention.scaled_dot_product_attention(q,grouped,grouped,enable_gqa=True)
            y.sync()
            assert y.location()=="device"


@pytest.mark.parametrize("dtype,length", [("float32",1), ("float32",129),
    ("float32",257), ("float16",257), ("bfloat16",513)])
def test_square_causal_query_tiles_preserve_head_strides(dtype,length):
    rng=np.random.default_rng(582)
    # Two batches and three heads are deliberate: a compact instead of
    # full-sequence BLAS stride can look correct for a single head. The odd
    # sequence lengths cover the last partial tile, and Dv differs from D.
    shapes=((2,3,length,11),(2,3,length,11),(2,3,length,7))
    tensors=[jt.array(rng.normal(size=s).astype("float32")).cast(dtype) for s in shapes]
    _run(tensors,dtype,causal=True)


def _causal_pair(q,k,v,scale=1.):
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        assert select_kernel(_SDPA_MATH_DOMAIN,q,k,v,is_causal=True,scale=scale) is not None
        actual=_materialize_and_check(attention.scaled_dot_product_attention(
            q,k,v,is_causal=True,scale=scale))
        with override_kernel(_SDPA_MATH_DOMAIN,"rocm",None):
            old=_materialize_and_check(attention.scaled_dot_product_attention(
                q,k,v,is_causal=True,scale=scale))
    np.testing.assert_allclose(actual,old,rtol=2e-5,atol=3e-6,equal_nan=True)
    return actual,old


def test_causal_legacy_finite_sentinel_on_extremely_negative_scores():
    # Upstream canonical attention uses -inf for masked future positions; when
    # unmasked FP32 QK products themselves overflow to -inf, every row has
    # max == -inf and matches the composite reference (NaN).
    length=257
    q=jt.full((1,1,length,1),-1e30,dtype="float32")
    k=jt.full((1,1,length,1),1e30,dtype="float32")
    v=jt.array(np.arange(length,dtype=np.float32).reshape(1,1,length,1))
    actual,old=_causal_pair(q,k,v)
    assert np.isnan(actual).all() and np.isnan(old).all()


def test_causal_future_k_nonfinite_is_masked_but_future_v_preserves_full_pv():
    # The last key/value lies outside the first 256-query QK prefix. The old
    # causal ternary masks a future NaN score, while full-length PV may still
    # propagate 0*NaN or 0*Inf from the masked future V. Never omit that V.
    length=257
    shape=(1,2,length,2)
    q=jt.ones(shape)
    kraw=np.ones(shape,dtype=np.float32);kraw[:,:,-1,:]=np.nan
    k=jt.array(kraw)
    v=jt.ones(shape)
    actual,old=_causal_pair(q,k,v)
    np.testing.assert_allclose(actual[:,:,:-1],1.,rtol=2e-5,atol=3e-6)
    assert np.isnan(actual[:,:,-1]).all()
    k=jt.ones(shape)
    vraw=np.ones(shape,dtype=np.float32)
    vraw[:,0,-1,0]=np.nan;vraw[:,1,-1,1]=np.inf
    actual,old=_causal_pair(q,k,jt.array(vraw))
    # Compare exceptional positions to the SDK's ordinary full PV, including
    # the very first tile. Do not demand a specific NaN representation.
    np.testing.assert_array_equal(np.isnan(actual),np.isnan(old))
    np.testing.assert_array_equal(np.isinf(actual),np.isinf(old))
    assert np.isnan(old[0,0,0,0]) and np.isnan(old[0,1,0,1])


def test_causal_tiling_admits_benchmark_geometry_and_reduces_tile_if_needed():
    # Admission only; do not materialize these large inputs. B4,H16,L1024,
    # D128 is the actual benchmark whose full score buffer exceeded the bound.
    with jt.no_grad():
        q=jt.empty((4,16,1024,128),dtype="bfloat16")
        assert select_kernel(_SDPA_MATH_DOMAIN,q,q,q) is None
        assert select_kernel(_SDPA_MATH_DOMAIN,q,q,q,is_causal=True) is not None
        # D200 pushes 256-query scores + widened buffers over the bound,
        # but the bounded 128-query tile still fits.
        q=jt.empty((4,16,1024,200),dtype="bfloat16")
        assert select_kernel(_SDPA_MATH_DOMAIN,q,q,q,is_causal=True) is not None
        # Neither candidate tile can fit an already-too-large FP32 staging area.
        q=jt.empty((4,16,2048,128),dtype="bfloat16")
        assert select_kernel(_SDPA_MATH_DOMAIN,q,q,q,is_causal=True) is None



def test_causal_128_query_tile_executes_under_workspace_limit():
    # 200 MiB of FP32 Q/K/V/output staging plus 64 MiB for a 256-row
    # full-width tile would exceed 256 MiB. The 128-row tile is 32 MiB.
    # Uniform scores and a head-specific, constant V have a closed-form
    # output; we need not construct the 256 MiB untiled score oracle.
    shape=(4,16,1024,200)
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        q=jt.zeros(shape,dtype="bfloat16")
        per_head=(jt.arange(64).float32()+1).reshape((4,16,1,1))
        v=per_head.broadcast(shape).bfloat16()
        assert select_kernel(_SDPA_MATH_DOMAIN,q,q,v,is_causal=True) is not None
        result=attention.scaled_dot_product_attention(q,q,v,is_causal=True)
        assert str(result.dtype)=="bfloat16"
        actual=_materialize_and_check(result)
        expected=np.broadcast_to(np.arange(1,65,dtype=np.float32).reshape(4,16,1,1), shape)
        np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('shape,budget,scale', [
    ((2,4,1025,769,16,32), 12 << 20, -2.),
    ((1,8,1027,773,16,64), 12 << 20, .125),
    ((2,4,2049,4097,16,32), 256 << 20, .25),
])
def test_large_fp32_attention_split_keeps_complete_key_rows(shape,budget,scale):
    from unittest import mock
    from jittor.backends.rocm.kernels import sdpa_math
    from jittor.backends.rocm.kernels.triton_causal import _device_arch
    if _device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('gfx928 product plan required')
    b,h,l,s,d,dv = shape
    rng = np.random.default_rng(659)
    q,k,v = [rng.normal(0,.2,size=geom).astype(np.float32) for geom in
             ((b,h,l,d),(b,h,s,d),(b,h,s,dv))]
    # Mix finite, tiny-probability and nonfinite output rows independently.
    q[0,0,-1,:] = -1e-30
    v[0,0,-1,0] = np.inf
    v[0,1,-1,1] = np.nan
    inputs = [jt.array(a) for a in (q,k,v)]
    # Retain the original production native workspace cap. Smaller Python
    # planning budgets exercise adjacent split geometries without huge tests.
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0,float32_matmul_precision='highest'), \
         mock.patch.object(sdpa_math,'_WORKSPACE_LIMIT',budget):
        provider = select_kernel(_SDPA_MATH_DOMAIN,*inputs,scale=scale)
        assert provider is not None
        with mock.patch.object(sdpa_math,'_inference_tile',wraps=sdpa_math._inference_tile) as tiles:
            actual = _materialize_and_check(attention.scaled_dot_product_attention(*inputs,scale=scale))
            sizes = [call.args[0].shape[-2] for call in tiles.call_args_list]
            assert 2 <= len(sizes) <= 4 and sum(sizes)==l
            assert all(call.args[1] is inputs[1] and call.args[2] is inputs[2] for call in tiles.call_args_list)
            qs,ks = sdpa_math._scale_factors(scale)
            for rows in sizes:
                scratch = b*h*(rows*s + (rows*d if qs != 1 else 0)
                                  + (s*d if ks != 1 else 0) + rows*dv)*4
                assert scratch<=budget
        with override_kernel(_SDPA_MATH_DOMAIN,'rocm',None):
            previous = _materialize_and_check(attention.scaled_dot_product_attention(*inputs,scale=scale))
        np.testing.assert_array_equal(np.isnan(actual),np.isnan(previous))
        np.testing.assert_array_equal(np.isposinf(actual),np.isposinf(previous))
        np.testing.assert_array_equal(np.isneginf(actual),np.isneginf(previous))
        np.testing.assert_allclose(actual,previous,rtol=2e-4,atol=3e-6,equal_nan=True)
        # Every query row is compared with the reference. Use bounded FP64
        # oracle blocks rather than allocating an extra complete score tensor.
        for start in range(0,l,128):
            stop=min(start+128,l)
            expected=_sdpa_oracle(q[...,start:stop,:], k, v, scale, None, 'float32')
            np.testing.assert_allclose(actual[...,start:stop,:],expected,
                                      rtol=2e-4,atol=3e-6,equal_nan=True)
        for x,a in zip(inputs,(q,k,v)):
            np.testing.assert_array_equal(x.numpy(),a)
        # A mask retains its prior owner. A native provider must not silently
        # widen the new split route to masked, causal or narrow storage.
        assert select_kernel(_SDPA_MATH_DOMAIN,*inputs,attn_mask=jt.ones((1,1,1,s)),scale=scale) is None
        assert select_kernel(_SDPA_MATH_DOMAIN,*[x.cast('float16') for x in inputs],scale=scale) is None
    with jt.flag_scope(no_grad=0,auto_graph_replay=0):
        assert select_kernel(_SDPA_MATH_DOMAIN,*inputs,scale=scale) is None


# ========================================================================
# test_rocm_sdpa_pv_plan.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops



def _pv_plan_reference(q, k, v, mask):
    with np.errstate(invalid='ignore', divide='ignore'):
        score = q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2)
        if mask is not None:
            valid = mask.any(-1, keepdims=True)
            score = np.where(mask, score, -np.inf)
            score = np.where(valid, score, 0.)
        else:
            valid = True
        e = np.exp(score - score.max(-1, keepdims=True))
        p = np.where(valid, e / e.sum(-1, keepdims=True), 0.)
        return (p @ v.astype(np.float64)).astype(np.float32)


def native(q, k, v, mask=None):
    masks = [] if mask is None else [mask]
    return get_library_ops('hipblas').hipblas_sdpa_math(q, k, v, masks, 1., 1., False)


def check(result, expected):
    result.sync()
    assert result.location() == 'device' and jt.core.dispatch_context([result])[0] == 'rocm'
    assert result.dtype == 'float32' and tuple(result.shape) == expected.shape
    np.testing.assert_allclose(result.numpy(), expected, rtol=2e-5, atol=3e-6, equal_nan=True)


@pytest.mark.parametrize('shape, masked', [
    ((2, 4, 384, 576, 32, 48), True),
    ((1, 8, 512, 512, 16, 64), True),
    ((1, 8, 257, 511, 32, 64), False),
    ((1, 8, 512, 512, 16, 128), False),
    ((1, 4, 512, 512, 16, 64), False),
])
def test_pv_plan_preserves_batched_rectangular_outputs_and_inputs(shape, masked):
    b, h, l, s, d, dv = shape
    rng = np.random.default_rng(652)
    q, k, v = [rng.normal(0,.2,size=x).astype('float32') for x in
               ((b,h,l,d), (b,h,s,d), (b,h,s,dv))]
    mask = None
    if masked:
        mask = rng.random((b,1,l,s)) > .25
        mask[..., 0, :] = False
        mask[..., -1, -1] = False
    qj, kj, vj = map(jt.array,(q,k,v))
    mj = None if mask is None else jt.array(mask)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, float32_matmul_precision='highest'):
        check(native(qj,kj,vj,mj),_pv_plan_reference(q,k,v,mask))
        # The second call uses the same plan, but a different input, not a
        # cached previous result. All operands remain immutable by the op.
        v2=v[::-1].copy() if b>1 else (v*.75).astype('float32')
        check(native(qj,kj,jt.array(v2),mj),_pv_plan_reference(q,k,v2,mask))
        for a,t in zip((q,k,v),(qj,kj,vj)):
            np.testing.assert_array_equal(t.numpy(),a)
        if mask is not None: np.testing.assert_array_equal(mj.numpy(),mask)


@pytest.mark.parametrize('strided_first', [False, True])
def test_pv_plan_accepts_both_value_layouts_for_the_same_geometry(strided_first):
    shape = (1, 8, 257, 265, 16, 32)
    b, h, l, s, d, dv = shape
    rng = np.random.default_rng(654)
    q, k = [rng.normal(0, .2, size=x).astype(np.float32) for x in ((b,h,l,d), (b,h,s,d))]
    qj, kj = jt.array(q), jt.array(k)
    layout_order = [strided_first, not strided_first, strided_first]
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1,
                                    float32_matmul_precision='highest'):
        for use_strides in layout_order:
            v = rng.normal(0, .2, size=(b,h,s,dv)).astype(np.float32)
            if use_strides:
                token_major = np.ascontiguousarray(v.transpose(0, 2, 1, 3))
                vj = jt.array(token_major).transpose(0, 2, 1, 3)
                assert tuple(vj._storage_strides()) == (h*s*dv, dv, h*dv, 1)
                assert not vj._storage_is_contiguous()
            else:
                vj = jt.array(v)
            check(native(qj,kj,vj),_pv_plan_reference(q,k,v,None))
            np.testing.assert_array_equal(vj.numpy(),v)


@pytest.mark.parametrize('dtype', ['float16','bfloat16','float32'])
@pytest.mark.parametrize('heads,kv_heads,length,dim', [(8,2,1,64),(8,8,65,80),
    (16,8,129,128),(8,2,255,96),(8,8,513,64),(8,2,4095,80)])
def test_decode_single_query_tiles(dtype, heads, kv_heads, length, dim):
    from jittor.backends.rocm.kernels import single_query_attention as provider
    if provider._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('Validated gfx928 device required')
    rng = np.random.default_rng(442)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        q,k,v = [jt.array(rng.normal(0,.4,shape).astype('float32')).cast(dtype)
                 for shape in ((1,heads,1,dim),(1,kv_heads,length,dim),(1,kv_heads,length,dim))]
        raw = [x.float32().numpy() for x in (q,k,v)]
        mask = rng.random((1,heads,1,length)) > .2
        mask[:,0] = False
        mask[:,1,0,0] = True
        out = provider.inference(q,k,v,attn_mask=jt.array(mask),enable_gqa=heads!=kv_heads,
                                 allow_reduced_precision=True)
        assert out is not None
        out.sync()
        assert out.location() == 'device' and jt.core.dispatch_context([out])[0] == 'rocm'
        expected = _pv_plan_reference(raw[0]/np.sqrt(dim),np.repeat(raw[1],heads//kv_heads,axis=1),
                                      np.repeat(raw[2],heads//kv_heads,axis=1),mask)
        np.testing.assert_allclose(out.float32().numpy(),expected,rtol=.005 if dtype=='bfloat16' else .001,
                                   atol=2e-5 if dtype=='float32' else 3e-4)


def test_decode_single_query_graph_replay():
    from jittor.backends.rocm.kernels import single_query_attention as provider
    if provider._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('Validated gfx928 device required')
    rng = np.random.default_rng(443)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        q,k = [jt.array(rng.normal(0,.4,shape).astype('float32')).cast('bfloat16')
               for shape in ((1,8,1,128),(1,2,255,128))]
        raw_q,raw_k = q.float32().numpy(), k.float32().numpy()
        def run(value,mask):
            return provider.inference(q,k,value,attn_mask=mask,enable_gqa=True,
                                      allow_reduced_precision=True)
        step = jt.capture_step(run, record=True)
        try:
            for _ in range(6):
                value = jt.array(rng.normal(0,.4,k.shape).astype('float32')).cast('bfloat16')
                mask = rng.random((1,8,1,255)) > .2
                mask[:,0] = False
                expected = _pv_plan_reference(raw_q/np.sqrt(128),np.repeat(raw_k,4,axis=1),
                    np.repeat(value.float32().numpy(),4,axis=1),mask)
                out = step(value,jt.array(mask))
                out.sync()
                assert out.location() == 'device'
                np.testing.assert_allclose(out.float32().numpy(),expected,rtol=.005,atol=3e-4)
            assert step.refused is None
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


def test_decode_single_query_split_nonfinite():
    from jittor.backends.rocm.kernels import single_query_attention as provider
    if provider._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('Validated gfx928 device required')
    q = np.ones((1,4,1,64),np.float32)
    k = np.zeros((1,4,255,64),np.float32)
    v = np.ones_like(k)
    k[0,0,17,0] = np.nan
    v[0,1,31,0] = np.inf
    v[0,2,32,0] = -np.inf
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        out = provider.inference(*map(jt.array,(q,k,v)),attn_mask=jt.zeros((1,1,1,255),dtype='bool'))
        out.sync()
        assert out.location() == 'device'
        actual = out.numpy()
        assert np.isnan(actual[0,0]).all()
        assert np.isnan(actual[0,1,0,0]) and np.isnan(actual[0,2,0,0])
        np.testing.assert_array_equal(actual[0,1:,0,1:],0.)
        np.testing.assert_array_equal(actual[0,3],0.)


def test_prepared_single_query_attention_reads_live_cache_extents(monkeypatch):
    from jittor.backends.rocm.kernels import single_query_attention as provider

    if provider._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('Validated gfx928 device required')
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        # Zero queries make this an exact mean over the allowed positions.
        # Interleave direct and split launches, also changing the head count
        # and the mask values while the prepared source stays shape agnostic.
        for length, heads, fill in ((21, 4, 2), (577, 6, -4), (37, 6, 5), (603, 4, 1)):
            q = jt.zeros((2, heads, 1, 48), dtype='bfloat16')
            k = jt.zeros((2, 2, length, 48), dtype=q.dtype)
            v = jt.full(k.shape, fill, dtype=q.dtype)
            mask = np.ones((2, 1, 1, length), dtype=bool)
            mask[1] = False
            y = provider.inference(q, k, v, attn_mask=jt.array(mask),
                                   enable_gqa=True, allow_reduced_precision=True)
            y.sync()
            assert y.location() == 'device' and not y.requires_grad
            assert jt.core.dispatch_context([y])[0] == 'rocm'
            expected = np.zeros((2, heads, 1, 48), dtype=np.float32)
            expected[0] = fill
            np.testing.assert_array_equal(y.float32().numpy(), expected)
        original = jt.code
        calls = []

        def code(*args, **kwargs):
            calls.append(kwargs['backend'])
            return original(*args, **kwargs)

        monkeypatch.setattr(jt, 'code', code)
        observed = provider.inference(q, k, v, attn_mask=jt.array(mask),
                                      enable_gqa=True, allow_reduced_precision=True)
        np.testing.assert_array_equal(observed.float32().numpy(), expected)
        assert calls == ['rocm']


def test_pv_plan_distinguishes_storage_cast_and_live_value_layout():
    # Exercise one logical geometry across both FP32 layouts and both narrow
    # output types in an alternating order. Narrow native inputs that have a
    # storage view must still follow the existing contiguous adaptation.
    b, h, l, s, d, dv = 1, 8, 257, 265, 16, 32
    rng = np.random.default_rng(656)
    q, k = [rng.normal(0,.2,size=x).astype(np.float32) for x in ((b,h,l,d),(b,h,s,d))]
    calls = [('float32', True), ('bfloat16', False), ('float16', True),
             ('float32', False), ('bfloat16', True), ('float16', False),
             ('float32', True)]
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1,
                                    float32_matmul_precision='highest'):
        for dtype, strided in calls:
            v = rng.normal(0,.2,size=(b,h,s,dv)).astype(np.float32)
            qj, kj = (jt.array(x).cast(dtype) for x in (q,k))
            if strided:
                base = jt.array(np.ascontiguousarray(v.transpose(0,2,1,3))).cast(dtype)
                vj = base.transpose(0,2,1,3)
                assert tuple(vj._storage_strides()) == (h*s*dv, dv, h*dv, 1)
                assert not vj._storage_is_contiguous()
            else:
                vj = jt.array(v).cast(dtype)
            values = [x.float32().numpy().copy() for x in (qj,kj,vj)]
            out = native(qj,kj,vj)
            out.sync()
            assert out.location() == 'device' and jt.core.dispatch_context([out])[0] == 'rocm'
            assert out.dtype == dtype and tuple(out.shape) == (b,h,l,dv)
            expected = _pv_plan_reference(*values, None)
            rtol, atol = {'float32':(2e-5,3e-6), 'float16':(.002,.002), 'bfloat16':(.008,.004)}[dtype]
            np.testing.assert_allclose(out.float32().numpy(),expected,rtol=rtol,atol=atol,equal_nan=True)
            np.testing.assert_array_equal(vj.float32().numpy(),values[2])


def test_pv_plan_nonfinite_values_and_replay():
    rng=np.random.default_rng(653)
    b,h,l,s,d,dv=1,8,512,512,16,32
    q,k,v=[rng.normal(0,.2,size=x).astype('float32') for x in
           ((b,h,l,d),(b,h,s,d),(b,h,s,dv))]
    mask=np.ones((b,1,l,s),dtype=bool)
    mask[...,0,:]=False
    mask[...,1:,-1]=False
    v[0,0,-1,0]=np.nan
    v[0,1,-1,1]=np.inf
    qj,kj,mj=map(jt.array,(q,k,mask))
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0,float32_matmul_precision='highest'):
        step=jt.capture_step(lambda value: native(qj,kj,value,mj),record=False)
        try:
            for i in range(5):
                value=np.roll(v,i,axis=-1).copy()
                check(step(jt.array(value)),_pv_plan_reference(q,k,value,mask))
            assert step.refused is None and step.stats['replayed']>=2
        finally:
            step.invalidate()


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('shape,masked', [
    ((1, 16, 512, 512, 32, 64), True),
    ((1, 8, 257, 511, 32, 48), False),
    ((1, 8, 1024, 1024, 16, 64), False),
    ((2, 2, 128, 256, 16, 31), True),
])
def test_narrow_pv_plan_casts_full_fp32_output_and_keeps_inputs(dtype,shape,masked):
    b,h,l,s,d,dv = shape
    rng = np.random.default_rng(654)
    raw = [rng.normal(0,.2,size=x).astype('float32') for x in
           ((b,h,l,d),(b,h,s,d),(b,h,s,dv))]
    tensors = [jt.array(x).cast(dtype) for x in raw]
    q,k,v = [x.float32().numpy().copy() for x in tensors]
    mask = None
    if masked:
        mask = rng.random((b,1,l,s)) > .25
        mask[...,0,:] = False
    mj = None if mask is None else jt.array(mask)
    tolerance = (0.002,0.002) if dtype=='float16' else (0.008,0.004)
    def check_narrow(t,expected):
        t.sync()
        assert t.location() == 'device' and jt.core.dispatch_context([t])[0]=='rocm'
        assert t.dtype == dtype and tuple(t.shape)==expected.shape
        np.testing.assert_allclose(t.float32().numpy(),expected,rtol=tolerance[0],atol=tolerance[1],equal_nan=True)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0,float32_matmul_precision='highest'):
        check_narrow(native(*tensors,mj),_pv_plan_reference(q,k,v,mask))
        v2=jt.array(v*.75).cast(dtype)
        check_narrow(native(*tensors[:2],v2,mj),_pv_plan_reference(q,k,v2.float32().numpy(),mask))
    for actual,expected in zip(tensors,(q,k,v)):
        np.testing.assert_array_equal(actual.float32().numpy(),expected)
    if masked: np.testing.assert_array_equal(mj.numpy(),mask)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_narrow_pv_plan_nonfinite_and_value_replay(dtype):
    rng = np.random.default_rng(655)
    b,h,l,s,d,dv=1,8,512,512,16,32
    q,k,v=[rng.normal(0,.2,size=x).astype('float32') for x in
           ((b,h,l,d),(b,h,s,d),(b,h,s,dv))]
    mask=np.ones((b,1,l,s),dtype=bool)
    mask[...,0,:]=False
    mask[...,1:,-1]=False
    v[0,0,-1,0]=np.nan
    v[0,1,-1,1]=np.inf
    qj,kj=[jt.array(x).cast(dtype) for x in (q,k)]
    q,k=[x.float32().numpy() for x in (qj,kj)]
    mj=jt.array(mask)
    tolerance=(0.002,0.002) if dtype=='float16' else (0.008,0.004)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0,float32_matmul_precision='highest'):
        step=jt.capture_step(lambda value:native(qj,kj,value,mj),record=False)
        try:
            for i in range(5):
                value=jt.array(np.roll(v,i,axis=-1).copy()).cast(dtype)
                out=step(value)
                out.sync()
                assert out.location()=='device' and out.dtype==dtype and jt.core.dispatch_context([out])[0]=='rocm'
                expected=_pv_plan_reference(q,k,value.float32().numpy(),mask)
                actual=out.float32().numpy()
                np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
                np.testing.assert_array_equal(np.isinf(actual),np.isinf(expected))
                np.testing.assert_allclose(actual,expected,rtol=tolerance[0],atol=tolerance[1],equal_nan=True)
            assert step.refused is None and step.stats['replayed']>=2
        finally:
            step.invalidate()


# ========================================================================
# test_rocm_sdpa_stride_layout.py
# ========================================================================

import importlib
from types import SimpleNamespace
from unittest import mock

import jittor as jt
import numpy as np
import pytest
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops
from jittor.backends.rocm.kernels import sdpa_math

_stride_attention = importlib.import_module('jittor.nn.functional.attention')


def _array(shape, rng, view, dtype='float32'):
    b,h,l,d = shape
    if view == 'token':
        # The sliced root gives an offset pointer as well as a non-dense layout.
        x = jt.array(rng.normal(0.,.3,(b,l+1,h,d)).astype('float32')).cast(dtype).sync()
        view = x[:,1:,:,:].permute(0,2,1,3)
        assert not view._storage_is_contiguous()
        if b == 1:
            assert view._storage_offset() == h*d
        return view
    if view == 'strided-channel':
        x = jt.array(rng.normal(0.,.3,(b,h,l,2*d)).astype('float32')).cast(dtype)
        return x[:,:,:,::2]
    return jt.array(rng.normal(0.,.3,shape).astype('float32')).cast(dtype)


def _read(x):
    x.sync()
    assert x.location()=='device' and jt.core.dispatch_context([x])[0]=='rocm'
    return x.float32().numpy().copy()


@pytest.mark.parametrize('b,h,l,k,d,dv,layout,scale,causal,dtype,expected', [
    (1,6,257,257,64,64,('token',)*3,.125,False,'float32',True),
    (1,4,129,193,32,48,('token','dense','token'),-0.75,False,'float32',True),
    (1,3,31,63,13,17,('token',)*3,2.,False,'float32',True),
    (1,5,7,11,19,7,('token',)*3,1.,False,'float32',True),
    (2,3,11,13,17,9,('token',)*3,.2,False,'float32',False),
    (1,3,13,13,16,7,('token',)*3,.25,True,'float32',False),
    (1,3,15,17,12,7,('token','strided-channel','token'),.125,False,'float32',False),
    (1,3,11,13,16,8,('token',)*3,.25,False,'float16',False),
])
def test_layout_admission_and_math_equivalence(b,h,l,k,d,dv,layout,scale,causal,dtype,expected):
    rng=np.random.default_rng(240)
    shapes=((b,h,l,d),(b,h,k,d),(b,h,k,dv))
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1):
        args=[_array(s,rng,v,dtype) for s,v in zip(shapes,layout)]
        for arg in args: arg.sync()
        old=get_library_ops('hipblas').hipblas_sdpa_math
        saved=[_read(t) for t in args]
        calls=[]
        def observed(q,k,v,m,qs,ks,causal):
            calls.append(tuple(not t._storage_is_contiguous() for t in (q,k,v)))
            return old(q,k,v,m,qs,ks,causal)
        with mock.patch.object(sdpa_math,'get_library_ops',return_value=SimpleNamespace(hipblas_sdpa_math=observed)):
            result=_stride_attention.scaled_dot_product_attention(*args,scale=scale,is_causal=causal)
        actual=_read(result)
        assert len(calls)==1 and any(calls[0])==expected
        assert result._storage_is_contiguous()
        qscale,kscale=sdpa_math._scale_factors(scale)
        reference=_read(old(*(t.contiguous() for t in args),[],qscale,kscale,causal))
        np.testing.assert_allclose(actual,reference,rtol=2e-5,atol=3e-6,equal_nan=True)
        for before,t in zip(saved,args):np.testing.assert_array_equal(before,_read(t))
        # Native library callers missing the public Python normalization
        # must still work for layouts outside the direct GEMM path.
        lowlevel=_read(old(*args,[],qscale,kscale,causal))
        np.testing.assert_allclose(lowlevel,reference,rtol=2e-5,atol=3e-6,equal_nan=True)


def test_mask_and_nonfinite_values_remain_strict():
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1):
        # Deliberately choose one fully masked row and nonfinite score/value
        # positions. The dense reference uses the same SDK FP32 traversal.
        shape=(1,9,3,4)
        raw=np.ones(shape,dtype=np.float32)
        q=jt.array(raw).permute(0,2,1,3)
        kraw=raw.copy();kraw[:,3,1,:]=np.nan
        vraw=raw.copy();vraw[:,4,2,0]=np.inf
        k,v=[jt.array(t).permute(0,2,1,3) for t in (kraw,vraw)]
        m=np.zeros((1,1,9,9),dtype=np.float32);m[:,:,1,:]=-np.inf;m[:,:,:,6]=-np.inf
        mask=jt.array(m)
        out=_read(_stride_attention.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=.125))
        ref=_read(_stride_attention.scaled_dot_product_attention(q.contiguous(),k.contiguous(),v.contiguous(),attn_mask=mask,scale=.125))
        np.testing.assert_allclose(out,ref,rtol=2e-5,atol=3e-6,equal_nan=True)


def test_strided_attention_replay_reads_live_values():
    rng=np.random.default_rng(399)
    def step(q,k,v):
        return _stride_attention.scaled_dot_product_attention(q.permute(0,2,1,3),k.permute(0,2,1,3),v.permute(0,2,1,3),scale=.3)
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1):
        compiled=jt.capture_step(step,record=False)
        try:
            for _ in range(5):
                args=[jt.array(rng.normal(0.,.3,(1,l,3,d)).astype('float32')) for l,d in [(13,16),(17,16),(17,8)]]
                actual=_read(compiled(*args))
                dense=[x.permute(0,2,1,3).contiguous() for x in args]
                reference=_read(_stride_attention.scaled_dot_product_attention(*dense,scale=.3))
                np.testing.assert_allclose(actual,reference,rtol=2e-5,atol=3e-6)
            assert compiled.refused is None and compiled.stats['replayed']>=2
        finally:
            compiled.invalidate()


# ========================================================================
# test_rocm_triton_causal.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import triton_causal
from jittor._runtime.dispatch import select_kernel, override_kernel
from jittor._runtime.backend_libraries import get_library
from jittor.nn.functional.attention import _scaled_dot_product_attention

_TRITON_DOMAIN = 'nn.fused_attention'
OPTIONS = dict(is_causal=True, allow_reduced_precision=True)


def require_hcu():
    module=get_library('hipblas')
    assert hasattr(module,'rocm_triton_causal_arch')
    if module.rocm_triton_causal_arch(jt.current_device()) != 'gfx928':
        pytest.skip('Validated HCU gfx928 Triton compiler/device required')
    if triton_causal._compiler_state() is None:
        pytest.skip('Optional vendor HCU Triton 3.8 unavailable')


@pytest.mark.parametrize('dtype,causal,m,n,d,group', [
    ('float16', True, 17, 17, 64, 1),
    ('bfloat16', False, 64, 129, 128, 2),
    ('bfloat16', True, 129, 67, 64, 3),
    ('float16', False, 256, 256, 128, 1),
    ('bfloat16', True, 512, 512, 64, 1),
    ('float16', True, 1024, 1024, 128, 2),
    ('bfloat16', True, 193, 157, 128, 3),
])
def test_hcu_flash_training(dtype, causal, m, n, d, group):
    from jittor.backends.rocm.kernels import triton_flash_training as flash
    require_hcu()
    rng=np.random.default_rng(930)
    with jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1):
        q,k,v=[jt.array(rng.normal(size=(2,l,h,d)).astype('float32')).cast(dtype)
               .permute(0,2,1,3).start_grad() for l,h in ((m,2*group),(n,2),(n,2))]
        dy=jt.array(rng.normal(size=q.shape).astype('float32')).cast(dtype).stop_grad()
        options=dict(is_causal=causal,enable_gqa=group!=1,allow_reduced_precision=True)
        assert flash.supported(q,k,v,**options)
        assert not flash.supported(q,k,v,**{**options,'allow_reduced_precision':False})
        with pytest.MonkeyPatch.context() as patch:
            calls=[]
            launch=flash._call
            def traced(*args,**kwargs):
                calls.append(len(args[4]))
                return launch(*args,**kwargs)
            patch.setattr(flash,'_call',traced)
            y=jt.nn.scaled_dot_product_attention(q,k,v,**options)
            grads=jt.grad((y*dy).sum(),[q,k,v])
            assert calls==[1,3]
        for t in (y,*grads):
            t.sync(); assert t.location()=='device' and t.dtype==q.dtype
        a,b,c,g=[t.float32().numpy() for t in (q,k,v,dy)]
        b=np.repeat(b,group,axis=1); c=np.repeat(c,group,axis=1)
        s=a@b.swapaxes(-1,-2)/np.sqrt(d)
        if causal:
            s=np.where(np.arange(m)[:,None]>=np.arange(n)[None,:],s,-np.inf)
        p=np.exp(s-s.max(-1,keepdims=True)); p/=p.sum(-1,keepdims=True)
        dp=g@c.swapaxes(-1,-2)
        ds=p*(dp-(p*dp).sum(-1,keepdims=True))/np.sqrt(d)
        dk=(ds.swapaxes(-1,-2)@a).reshape(2,2,group,n,d).sum(2)
        dv=(p.swapaxes(-1,-2)@g).reshape(2,2,group,n,d).sum(2)
        for t,ref in zip((y,*grads),(p@c,ds@b,dk,dv)):
            actual=t.float32().numpy()
            np.testing.assert_allclose(actual,ref,rtol=.035 if dtype=='bfloat16' else .008,
                                       atol=.025 if dtype=='bfloat16' else .004)


def test_hcu_flash_training_hvp():
    require_hcu()
    rng=np.random.default_rng(71)
    raw=[rng.normal(0,.3,size=(1,h,17,64)).astype('float32') for h in (2,1,1)]
    upstream=jt.array(rng.normal(0,.3,size=raw[0].shape).astype('float32')).bfloat16().stop_grad()
    directions=[jt.array(rng.normal(0,.3,size=x.shape).astype('float32')).bfloat16().stop_grad() for x in raw]
    def run(fused):
        q,k,v=[jt.array(x).bfloat16().start_grad() for x in raw]
        y=jt.nn.scaled_dot_product_attention(q,k,v,enable_gqa=True,is_causal=True,
                                            allow_reduced_precision=fused)
        first=jt.grad((y*upstream).sum(),[q,k,v],retain_graph=True)
        return [x.float32().numpy() for x in jt.grad(sum((x*d).sum() for x,d in zip(first,directions)),[q,k,v])]
    with jt.flag_scope(auto_graph_replay=0):
        for got,ref in zip(run(True),run(False)):
            np.testing.assert_allclose(got,ref,rtol=.04,atol=.003)


def test_hcu_flash_training_graph_replay():
    from jittor.backends.rocm.kernels import triton_flash_training as flash
    require_hcu()
    def step(q,k,v,dy):
        y=jt.nn.scaled_dot_product_attention(q,k,v,is_causal=True,allow_reduced_precision=True)
        return [y,*jt.grad((y*dy).sum(),[q,k,v])]
    cap=jt.capture_step(step,record=True)
    try:
        for i in range(5):
            args=[jt.randn((1,2,129,64)).bfloat16().start_grad() for _ in range(4)]
            assert flash.supported(*args[:3],is_causal=True,allow_reduced_precision=True)
            expected=[x.float32().numpy() for x in step(*args)]
            actual=cap(*args)
            for x,ref in zip(actual,expected):
                np.testing.assert_allclose(x.float32().numpy(),ref,rtol=.01,atol=.005)
        assert cap.refused is None
        assert cap.stats['graph']>0,cap._graph_refused
    finally:
        cap.invalidate()


def materialize(value):
    value.sync()
    assert value.location()=='device' and jt.core.dispatch_context([value])[0]=='rocm'
    assert not value.requires_grad and str(value.dtype)=='bfloat16'
    return value.float32().numpy().copy()


def round_bf16(x):
    u=np.asarray(x,dtype=np.float32).view(np.uint32)
    return ((u+0x7fff+((u>>16)&1)) & 0xffff0000).view(np.float32)


def _triton_reference(values):
    q,k,v=values; length=q.shape[-2]; head=q.shape[-1]
    score=(q.astype(np.float64)/np.sqrt(head))@k.astype(np.float64).swapaxes(-1,-2)
    score[...,np.triu_indices(length,1)[0],np.triu_indices(length,1)[1]]=-np.inf
    exp=np.exp(score-score.max(-1,keepdims=True))
    prob=exp/exp.sum(-1,keepdims=True)
    return round_bf16(prob@v.astype(np.float64))


@pytest.mark.parametrize('length',[1024,2048])
def test_hcu_default_fused_values_and_noncontiguous_input(length):
    require_hcu()
    rng=np.random.default_rng(231)
    raw=rng.normal(size=(1,length,3,1,128)).astype(np.float32)
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        base=jt.array(raw).cast('bfloat16'); saved=materialize(base)
        tensors=[base.permute(2,0,3,1,4)[i] for i in range(3)]
        inputs=[materialize(t) for t in tensors]
        selected=select_kernel(_TRITON_DOMAIN,*tensors,**OPTIONS)
        assert selected is not None and selected.__name__=='_triton_causal'
        actual=materialize(_scaled_dot_product_attention(*tensors,**OPTIONS))
        expected=_triton_reference(inputs)
        np.testing.assert_allclose(actual,expected,rtol=.02,atol=.008)
        np.testing.assert_array_equal(materialize(base),saved)
        # Earlier rows must not depend on keys/values in a future suffix.
        q,k,v=tensors
        changed=v.clone();changed[:,:,length//2:,:]=0
        got=materialize(_scaled_dot_product_attention(q,k,changed,**OPTIONS))
        np.testing.assert_array_equal(got[:,:,:length//2],actual[:,:,:length//2])
        assert np.max(np.abs(got[:,:,length//2:]-actual[:,:,length//2:]))>.01


@pytest.mark.parametrize('length',[1024,2048,3072,4096])
def test_hcu_nonfinite_causal_boundaries(length):
    require_hcu()
    shape=(1,3,length,128)
    q=np.zeros(shape,np.float32);k=np.zeros(shape,np.float32);v=np.ones(shape,np.float32)
    q[0,0,10,0]=np.nan; k[0,0,length//2+6,0]=np.nan
    # Fused causal kernels skip later key tiles. Within an actually visited
    # tile, 0*NaN/Inf in a masked value channel follows the fused product's
    # nonfinite behavior; no host finiteness check or host fallback.
    # Place V in the second half of a logical 128-row tile, where a
    # 64-row physical-only traversal would incorrectly hide it.
    pos=length//2+70
    v[0,1,pos,0]=np.nan;v[0,2,pos,0]=np.inf;v[0,2,pos,1]=-np.inf
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        inputs=[jt.array(t).cast('bfloat16') for t in (q,k,v)]
        assert select_kernel(_TRITON_DOMAIN,*inputs,**OPTIONS) is not None
        out=materialize(_scaled_dot_product_attention(*inputs,**OPTIONS))
        assert np.isnan(out[0,0,10]).all()
        assert np.isnan(out[0,0,length//2+6:]).all()
        expected=out[0,0,:length//2+6].copy();expected[10]=1.
        np.testing.assert_array_equal(expected,np.ones_like(expected))
        first_tile=pos//128*128
        np.testing.assert_array_equal(out[0,1:,:first_tile],1.)
        assert np.isnan(out[0,1,first_tile:,0]).all()
        assert np.isnan(out[0,2,first_tile:pos,0]).all()
        assert np.isposinf(out[0,2,pos:,0]).all()
        assert np.isnan(out[0,2,first_tile:pos,1]).all()
        assert np.isneginf(out[0,2,pos:,1]).all()
        np.testing.assert_array_equal(out[0,1,:,1:],1.)
        np.testing.assert_array_equal(out[0,2,:,2:],1.)


@pytest.mark.parametrize('causal', [False, True])
def test_hcu_split_first_key_tile_preserves_nonfinite_normalization(causal):
    require_hcu()
    shape = (1, 3, 512, 96)
    keys = np.zeros(shape, dtype=np.float32)
    keys[0, 0, :32, 0] = -np.inf
    keys[0, 1, :64, 0] = -np.inf
    keys[0, 2, :32, 0] = -np.inf
    values = np.ones(shape, dtype=np.float32)
    values[0, 2, 0, 0] = np.inf
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        q = jt.ones(shape, dtype='bfloat16')
        k, v = (jt.array(x).bfloat16() for x in (keys, values))
        out = triton_causal.inference(q, k, v, is_causal=causal, allow_reduced_precision=True)
        got = materialize(out)
        if causal:
            assert np.isnan(got[0, 0, :32]).all()
        np.testing.assert_array_equal(got[0, 0, 32 if causal else 0:], 1.)
        assert np.isnan(got[0, 1]).all()
        assert np.isnan(got[0, 2, :, 0]).all()
        np.testing.assert_array_equal(got[0, 2, 32:, 1:], 1.)


def test_hcu_guards_and_math_provider_independence(monkeypatch):
    # Does not require the optional dependency: unsupported inputs must be
    # refused even when the optional compiler isn't installed.
    q=jt.zeros((1,1,1024,128),dtype='bfloat16')
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        for kw in ({'allow_reduced_precision':False},
                   {'dropout_p':.1},{'scale':.125},{'enable_gqa':True},
                   {'attn_mask':jt.ones((1,1,1,1),dtype='bool')}):
            assert not triton_causal.supported(q,q,q,**{**OPTIONS,**kw})
        for shape in ((1,1,64,32),(1,1,128,128),(1,1,511,128),(1,1,2048,129),
                      (1,1,4097,128),(1,1,5120,128)):
            x=jt.zeros(shape,dtype='bfloat16')
            assert not triton_causal.supported(x,x,x,**OPTIONS)
        assert not triton_causal.supported(q,q,q[:,:,:512],**OPTIONS)
        assert not triton_causal.supported(q.float32(),q.float32(),q.float32(),**OPTIONS)
        monkeypatch.setattr(triton_causal,'_compiler_state',lambda:None)
        assert not triton_causal.supported(q,q,q,**OPTIONS)
        # Strict math/default native policy is deliberately not fused.
        x=jt.ones((1,1,3,4),dtype='bfloat16')
        assert select_kernel(_TRITON_DOMAIN,x,x,x,**OPTIONS) is None
        np.testing.assert_array_equal(materialize(jt.nn.scaled_dot_product_attention(x,x,x,is_causal=True)),1.)
    with jt.flag_scope(no_grad=0):
        assert not triton_causal.supported(q,q,q,**OPTIONS)
        x=jt.randn((1,1,3,4)).start_grad()
        y=_scaled_dot_product_attention(x,x,x,is_causal=True)
        grad=jt.grad(y.sum(),x);grad.sync()
        assert grad.location()=='device' and np.isfinite(grad.numpy()).all()


@pytest.mark.parametrize('length',[1024,2048])
def test_hcu_compact_gqa_mapping_default_scale_and_noncontiguous(length):
    require_hcu()
    import math
    rng=np.random.default_rng(431)
    # Multiple batches catch confusing the compact head stride with the
    # query stride. Distinct per-head values catch interleaved vs contiguous
    # grouping. Physical K/V retain only half the number of heads.
    q0=rng.normal(size=(2,length,4,128)).astype(np.float32)
    kv0=rng.normal(size=(2,length,2,2,128)).astype(np.float32)
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        q=jt.array(q0).cast('bfloat16').permute(0,2,1,3)
        kv=jt.array(kv0).cast('bfloat16'); saved=materialize(kv)
        k,v=[kv[:,:,i].permute(0,2,1,3) for i in (0,1)]
        scale=1./math.sqrt(128)
        options={**OPTIONS,'scale':scale}
        domain='nn.fused_attention_gqa'
        selected=select_kernel(domain,q,k,v,**options)
        assert selected is not None and selected.__name__=='_triton_causal_gqa'
        got=materialize(_scaled_dot_product_attention(q,k,v,enable_gqa=True,**options))
        a,b,c=[materialize(t) for t in (q,k,v)]
        for bi in range(2):
            for head in range(4):
                expected=_triton_reference((a[bi:bi+1,head:head+1],b[bi:bi+1,head//2:head//2+1],
                                    c[bi:bi+1,head//2:head//2+1]))
                np.testing.assert_allclose(got[bi:bi+1,head:head+1],expected,rtol=.02,atol=.008)
        np.testing.assert_array_equal(materialize(kv),saved)
        assert tuple(k.shape)==(2,2,length,128)
        assert not triton_causal.supported(q,k,v,**options)
        assert not triton_causal.supported_gqa(q,k,v,**{**options,'scale':.1})
        assert not triton_causal.supported_gqa(q,k,v,**{**options,'allow_reduced_precision':False})
        assert triton_causal.supported_gqa(q,k[:,:1],v[:,:1],**options)
        # A changed compact KV group must not affect the other group's heads.
        changed=v.contiguous().clone();changed[:,1]=0
        out=materialize(_scaled_dot_product_attention(q,k,changed,enable_gqa=True,**options))
        np.testing.assert_array_equal(out[:,:2],got[:,:2]);np.testing.assert_array_equal(out[:,2:],0.)


@pytest.mark.parametrize('length',[1024,3072,4096])
def test_hcu_compact_gqa_nonfinite_shared_group(length):
    require_hcu()
    shape=(1,4,length,128);kv_shape=(1,2,length,128)
    q=np.zeros(shape,np.float32);k=np.zeros(kv_shape,np.float32);v=np.ones(kv_shape,np.float32)
    pos=length*3//4+70
    v[0,0,pos,0]=np.nan;k[0,1,length//2+6,0]=np.nan
    # Both query heads in group zero see the same NaN V; the other
    # group's K NaN propagates to its own heads only. A Q NaN affects just
    # that query row/head, not the other query sharing K/V.
    q[0,0,10,0]=np.nan
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        inputs=[jt.array(t).cast('bfloat16') for t in (q,k,v)]
        assert select_kernel('nn.fused_attention_gqa',*inputs,**OPTIONS) is not None
        out=materialize(_scaled_dot_product_attention(*inputs,enable_gqa=True,**OPTIONS))
        assert np.isnan(out[0,0,10]).all()
        np.testing.assert_array_equal(out[0,1,10],1.)
        first_tile=pos//128*128
        assert np.isnan(out[0,:2,first_tile:,0]).all()
        np.testing.assert_array_equal(out[0,1,:first_tile],1.)
        np.testing.assert_array_equal(out[0,2:,:length//2+6],1.)
        assert np.isnan(out[0,2:,length//2+6:]).all()


@pytest.mark.parametrize('length', [3072, 4096])
@pytest.mark.parametrize('group', [1, 2])
def test_hcu_long_causal_finite_values_and_head_mapping(length, group):
    require_hcu()
    rng = np.random.default_rng(1935)
    batch, heads, dim = 2, 4, 128
    shapes = ((batch, length, heads, dim),
              (batch, length, heads // group, dim),
              (batch, length, heads // group, dim))
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        # Noncontiguous storage plus multiple batches distinguishes compact
        # head mapping from mistakenly using the query-head stride for K/V.
        q, k, v = [jt.array(rng.normal(size=shape).astype(np.float32)).cast('bfloat16').permute(0, 2, 1, 3)
                   for shape in shapes]
        domain = _TRITON_DOMAIN if group == 1 else 'nn.fused_attention_gqa'
        selected = select_kernel(domain, q, k, v, **OPTIONS)
        assert selected is not None and selected.__name__ == ('_triton_causal' if group == 1 else '_triton_causal_gqa')
        out = materialize(_scaled_dot_product_attention(q, k, v, enable_gqa=group != 1, **OPTIONS))
        qa, ka, va = [materialize(t) for t in (q, k, v)]
        # FP64 oracle for boundary, interior, and last rows of every head.
        rows = np.unique([0, 1, 63, 64, 127, 128, length // 2, length - 2, length - 1])
        for b in range(batch):
            for h in range(heads):
                score = (qa[b, h, rows].astype(np.float64) / np.sqrt(dim)) @ ka[b, h // group].astype(np.float64).T
                score[np.arange(length)[None, :] > rows[:, None]] = -np.inf
                prob = np.exp(score - score.max(-1, keepdims=True)); prob /= prob.sum(-1, keepdims=True)
                np.testing.assert_allclose(out[b, h, rows], round_bf16(prob @ va[b, h // group].astype(np.float64)),
                                           rtol=.02, atol=.008)
        changed = v.contiguous().clone(); changed[:, :, length // 2:] = 0
        observed = materialize(_scaled_dot_product_attention(q, k, changed, enable_gqa=group != 1, **OPTIONS))
        np.testing.assert_array_equal(observed[:, :, :length // 2], out[:, :, :length // 2])
        assert np.max(np.abs(observed[:, :, length // 2:] - out[:, :, length // 2:])) > .01
        np.testing.assert_array_equal(materialize(v), va)


@pytest.mark.parametrize('length,dim',[(512,64),(769,64),(1101,64),(2048,64),(4096,64),(1024,128)])
def test_hcu_noncausal_values_tail_and_layout(length,dim):
    require_hcu()
    rng=np.random.default_rng(891)
    raw=rng.normal(size=(1,length,3,2,dim)).astype(np.float32)
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        base=jt.array(raw).cast('bfloat16');saved=materialize(base)
        tensors=[base.permute(2,0,3,1,4)[i] for i in range(3)]
        options=dict(is_causal=False,allow_reduced_precision=True)
        selected=select_kernel(_TRITON_DOMAIN,*tensors,**options)
        assert selected is not None and selected.__name__=='_triton_causal'
        out=materialize(_scaled_dot_product_attention(*tensors,**options))
        q,k,v=[materialize(t) for t in tensors]
        # Evaluate every head at a mix of first, interior and final rows in
        # FP64 without allocating a full L*L _triton_reference for the largest shape.
        rows=np.unique([0,1,63,64,length//2,length-2,length-1])
        score=(q[:,:,rows].astype(np.float64)/np.sqrt(dim))@k.astype(np.float64).swapaxes(-1,-2)
        prob=np.exp(score-score.max(-1,keepdims=True));prob/=prob.sum(-1,keepdims=True)
        np.testing.assert_allclose(out[:,:,rows],round_bf16(prob@v.astype(np.float64)),rtol=.02,atol=.008)
        np.testing.assert_array_equal(materialize(base),saved)
        # A tail key contributes to *every* query row (no causal mask).
        shape=(1,1,length,dim);z=jt.zeros(shape,dtype='bfloat16');tail=z.clone();tail[:,:,-1:,:]=16
        result=materialize(_scaled_dot_product_attention(z,z,tail,**options))
        np.testing.assert_allclose(result,16./length,rtol=.01,atol=1e-5)
        assert not triton_causal.supported(tensors[0],tensors[1][:,:,:length-1],tensors[2][:,:,:length-1],**options)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('dim', [32, 64, 72, 80, 88, 96, 112, 128])
@pytest.mark.parametrize('length,causal', [(512, False), (513, False), (512, True), (513, True)])
def test_hcu_attention_token_rows(dtype, dim, length, causal):
    require_hcu()
    rng = np.random.default_rng(276)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1):
        inputs = [jt.array(rng.normal(0, .5, (1, length, 2, dim)).astype('float32'))
                  .cast(dtype).permute(0, 2, 1, 3) for _ in range(3)]
        opts = dict(is_causal=causal, allow_reduced_precision=True)
        out = triton_causal.inference(*inputs, **opts)
        assert out is not None
        out.sync()
        assert out.location() == 'device' and out.dtype == inputs[0].dtype
        if not causal:
            assert out.permute(0, 2, 1, 3)._storage_is_contiguous()
        q, k, v = [t.float32().numpy().astype(np.float64) for t in inputs]
        score = q @ k.swapaxes(-1, -2) / np.sqrt(dim)
        if causal:
            score = np.where(np.arange(length)[:, None] >= np.arange(length)[None, :], score, -np.inf)
        prob = np.exp(score - score.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        np.testing.assert_allclose(out.float32().numpy(), prob @ v, rtol=.02, atol=.003)


@pytest.mark.parametrize('lq,lk,dim,group,token_major', [
    (768, 123, 72, 1, True),
    (617, 205, 64, 2, False),
    (1024, 512, 96, 1, True),
    (1009, 497, 128, 3, False),
])
def test_hcu_rectangular_fused_attention(lq, lk, dim, group, token_major):
    require_hcu()
    rng = np.random.default_rng(732)
    b, h = 2, 6
    def tensor(heads, length):
        shape = (b, length, heads, dim) if token_major else (b, heads, length, dim)
        data = jt.array(rng.normal(0, .5, size=shape).astype('float32')).bfloat16()
        return data.permute(0, 2, 1, 3) if token_major else data
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1):
        q, k, v = tensor(h, lq), tensor(h // group, lk), tensor(h // group, lk)
        assert q._storage_is_contiguous() != token_major
        options = dict(allow_reduced_precision=True, enable_gqa=group != 1)
        assert triton_causal.supported(q, k, v, **options)
        assert not triton_causal.supported(q, k, v, **options, is_causal=True)
        assert not triton_causal.supported(q, k, v, **{**options, 'allow_reduced_precision': False})
        out = triton_causal.inference(q, k, v, **options)
        got = materialize(out)
        assert out.location() == 'device'
        if token_major:
            assert out.permute(0, 2, 1, 3)._storage_is_contiguous()
        qa, ka, va = [materialize(t).astype(np.float64) for t in (q, k, v)]
        score = (qa / np.sqrt(dim)) @ ka.repeat(group, axis=1).swapaxes(-1, -2)
        weights = np.exp(score - score.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(got, round_bf16(weights @ va.repeat(group, axis=1)),
                                   atol=.002, rtol=.01)


def test_hcu_compact_key_limit_and_nonfinite_tail():
    require_hcu()
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        q = jt.zeros((1, 4, 1024, 72), dtype='float16')
        k = jt.zeros((1, 4, 513, 72), dtype='float16')
        raw = np.ones((1, 4, 513, 72), dtype=np.float32)
        # Exercise nonfinite values in the separate output fragment too.
        raw[0, 0, 510, 71] = np.inf
        raw[0, 1, 510, 64] = np.nan
        raw[0, 2, 511:] = np.nan  # Outside the logical key length.
        v = jt.array(raw).float16()
        opts = dict(allow_reduced_precision=True)
        assert not triton_causal.supported(q, k, v, **opts)
        assert not triton_causal.supported(q[:, :, :-3], k[:, :, :511], v[:, :, :511], **opts)
        out = triton_causal.inference(q, k[:, :, :511], v[:, :, :511], **opts)
        assert out is not None
        out.sync()
        assert out.location() == 'device' and jt.core.dispatch_context([out])[0] == 'rocm'
        assert str(out.dtype) == 'float16' and not out.requires_grad
        got = out.float32().numpy()
        assert np.isposinf(got[0, 0, :, 71]).all()
        assert np.isnan(got[0, 1, :, 64]).all()
        np.testing.assert_array_equal(got[0, 0, :, :71], 1.)
        np.testing.assert_array_equal(got[0, 1, :, :64], 1.)
        np.testing.assert_array_equal(got[0, 1, :, 65:], 1.)
        np.testing.assert_array_equal(got[0, 2:], 1.)


@pytest.mark.parametrize('length,dim',[(512,64),(1101,64),(2048,128)])
def test_hcu_noncausal_nonfinite_boundaries(length,dim):
    require_hcu()
    shape=(1,4,length,dim);q=np.zeros(shape,np.float32);k=np.zeros(shape,np.float32);v=np.ones(shape,np.float32)
    q[0,0,10,0]=np.nan;k[0,1,-1,0]=np.nan;v[0,2,-1,0]=np.nan;v[0,3,-1,0]=np.inf
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        tensors=[jt.array(t).cast('bfloat16') for t in (q,k,v)]
        options=dict(is_causal=False,allow_reduced_precision=True)
        assert select_kernel(_TRITON_DOMAIN,*tensors,**options) is not None
        out=materialize(_scaled_dot_product_attention(*tensors,**options))
        assert np.isnan(out[0,0,10]).all()
        rest=out[0,0].copy();rest[10]=1.;np.testing.assert_array_equal(rest,1.)
        assert np.isnan(out[0,1]).all()
        assert np.isnan(out[0,2,:,0]).all()
        assert np.isposinf(out[0,3,:,0]).all()
        np.testing.assert_array_equal(out[0,2:,:,1:],1.)


def test_hcu_noncausal_admission_does_not_change_strict_policy(monkeypatch):
    q=jt.zeros((1,1,1101,64),dtype='bfloat16')
    opts=dict(is_causal=False,allow_reduced_precision=True)
    with jt.no_grad(),jt.flag_scope(auto_graph_replay=0):
        for kw in ({'allow_reduced_precision':False},{'dropout_p':.1},{'scale':.25},
                   {'enable_gqa':True},{'attn_mask':jt.ones((1,1,1,1),dtype='bool')}):
            assert not triton_causal.supported(q,q,q,**{**opts,**kw})
        for shape in ((1,1,511,64),(1,1,4097,64),(1,1,1024,129)):
            x=jt.zeros(shape,dtype='bfloat16');assert not triton_causal.supported(x,x,x,**opts)
        monkeypatch.setattr(triton_causal,'_compiler_state',lambda:None)
        assert not triton_causal.supported(q,q,q,**opts)
        # The existing math provider is still correct without the compiler.
        x=jt.ones((1,1,512,64),dtype='bfloat16')
        np.testing.assert_array_equal(materialize(_scaled_dot_product_attention(x,x,x,**opts)),1.)
    with jt.flag_scope(no_grad=0):
        assert not triton_causal.supported(q,q,q,**opts)


def test_cache_root_resolves_live_paths(tmp_path, monkeypatch):
    # Stable lookups hit the directory-identity cache. A live symlink change
    # selects its new target; moving that target invalidates the old absolute
    # pathname even when its inode is the same.
    from pathlib import Path
    first = tmp_path/'first'
    second = tmp_path/'second'
    first.mkdir()
    second.mkdir()
    alias = tmp_path/'alias'
    alias.symlink_to(first, target_is_directory=True)
    triton_causal._resolved_cache_root.cache_clear()
    try:
        assert triton_causal._cache_root(str(alias)) == str(first.resolve())
        before = triton_causal._resolved_cache_root.cache_info().hits
        assert triton_causal._cache_root(str(alias)) == str(first.resolve())
        assert triton_causal._resolved_cache_root.cache_info().hits == before+1
        replacement = tmp_path/'replacement'
        replacement.symlink_to(second, target_is_directory=True)
        replacement.replace(alias)
        assert triton_causal._cache_root(str(alias)) == str(second.resolve())
        moved = second.rename(tmp_path/'moved')
        replacement.symlink_to(moved, target_is_directory=True)
        replacement.replace(alias)
        assert triton_causal._cache_root(str(alias)) == str(moved.resolve())
        for cwd in (first, moved):
            monkeypatch.chdir(cwd)
            child = cwd/'cache'
            child.mkdir()
            assert triton_causal._cache_root('cache') == str(child.resolve())
            assert triton_causal._cache_root('../alias/..') == str(Path('../alias/..').resolve())
        nested = first/'nested'
        nested.mkdir()
        replacement.symlink_to(nested, target_is_directory=True)
        replacement.replace(alias)
        assert triton_causal._cache_root(str(alias/'..')) == str(first.resolve())
        nonexistent = tmp_path/'missing'/'cache'
        assert triton_causal._cache_root(str(nonexistent)) == str(nonexistent.resolve())
    finally:
        triton_causal._resolved_cache_root.cache_clear()


def test_hcu_cache_root_rebind_compiles_and_loads_live_directory(tmp_path, monkeypatch):
    require_hcu()
    first = tmp_path/'first'
    second = tmp_path/'second'
    first.mkdir()
    second.mkdir()
    alias = tmp_path/'alias'
    alias.symlink_to(first, target_is_directory=True)
    replacement = tmp_path/'replacement'
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        x = jt.randn((1,1,512,32)).cast('bfloat16')
        x.sync()
        def run(path):
            # The native cache_path is immutable after startup. Simulate a
            # different startup path only at the provider's flag read; keep the
            # actual runtime, optional compiler, tensors and HIP loader real.
            class Flags:
                cache_path = str(path)
                def __getattr__(self, name):
                    return getattr(jt.flags, name)
            class Runtime:
                flags = Flags()
                def __getattr__(self, name):
                    return getattr(jt, name)
            with monkeypatch.context() as scope:
                scope.setattr(triton_causal, 'jt', Runtime())
                out = triton_causal.inference(x,x,x,**OPTIONS)
                assert out is not None
                out.sync()
            return materialize(out)
        expected = run(first)
        np.testing.assert_array_equal(run(alias),expected)
        assert len(list((first/'rocm_triton_causal').glob('*/kernel.json'))) == 1
        replacement.symlink_to(second, target_is_directory=True)
        replacement.replace(alias)
        np.testing.assert_array_equal(run(alias),expected)
        np.testing.assert_array_equal(run(second),expected)
        for root in (first,second):
            assert len(list((root/'rocm_triton_causal').glob('*/kernel.json'))) == 1
            assert len(list((root/'rocm_triton_causal').glob('*/kernel-*.hsaco'))) == 1


# ========================================================================
# test_rocm_gated_delta.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from _helpers.rocm import native_rocm
from jittor.nn.serving_ops import try_gated_delta_decode




def _reference(query, key, value, g, beta, state, normalize):
    query, key, value, g, beta = [x.astype(np.float32)[:, 0]
                                  for x in (query, key, value, g, beta)]
    if normalize:
        query = query / np.sqrt((query * query).sum(-1, keepdims=True) + 1e-6)
        key = key / np.sqrt((key * key).sum(-1, keepdims=True) + 1e-6)
    query *= np.float32(query.shape[-1] ** -0.5)
    if state is None:
        state = np.zeros((*key.shape, value.shape[-1]), dtype=np.float32)
    decayed = state * np.exp(g)[..., None, None]
    delta = (value - (decayed * key[..., None]).sum(-2)) * beta[..., None]
    updated = decayed + key[..., None] * delta[..., None, :]
    output = (updated * query[..., None]).sum(-2)[:, None]
    return output, updated


@pytest.mark.parametrize("dtype,shape,normalize,has_state,keep_state", [
    ("bfloat16", (1, 48, 128, 128), True, True, True),
    ("bfloat16", (1, 16, 128, 128), True, True, True),
    ("float16", (2, 3, 17, 19), True, False, True),
    ("float32", (2, 2, 129, 13), False, True, False),
    ("float32", (1, 1, 1, 1), False, False, False),
])
def test_gated_delta_decode(dtype, shape, normalize, has_state, keep_state):
    batch, heads, key_width, value_width = shape
    rng = np.random.default_rng(194)
    q = jt.array(rng.normal(0, 0.2, (batch, 1, heads, key_width)), dtype=dtype).stop_grad()
    k = jt.array(rng.normal(0, 0.2, (batch, 1, heads, key_width)), dtype=dtype).stop_grad()
    v = jt.array(rng.normal(0, 0.2, (batch, 1, heads, value_width)), dtype=dtype).stop_grad()
    g = jt.array(rng.uniform(-2, 0, (batch, 1, heads)), dtype="float32").stop_grad()
    beta = jt.array(rng.uniform(0, 1, (batch, 1, heads)), dtype=dtype).stop_grad()
    state = None
    if has_state:
        # The transposed state also covers materializing from a strided view.
        state = jt.array(rng.normal(0, 0.1, (batch, heads, value_width, key_width)),
                         dtype="float32").transpose(0, 1, 3, 2).stop_grad()
    args = (q, k, v, g, beta, state)
    snapshots = [x.float32().numpy().copy() if x is not None else None for x in args]
    expected, expected_state = _reference(*snapshots, normalize)
    expected = jt.array(expected, dtype=dtype).float32().numpy()

    def run():
        output, new_state = try_gated_delta_decode(
            *args, output_final_state=keep_state, use_qk_l2norm_in_kernel=normalize)
        output.sync()
        assert output.location() == "device"
        assert output.dtype == q.dtype and tuple(output.shape) == tuple(v.shape)
        output = output.float32().numpy().copy()
        if keep_state:
            new_state.sync()
            assert new_state.location() == "device" and new_state.dtype == jt.float32
            new_state = new_state.numpy().copy()
        else:
            assert new_state is None
        return output, new_state

    output, actual_state = run()
    tolerance = {"bfloat16": 0.008, "float16": 0.001, "float32": 1e-5}[dtype]
    np.testing.assert_allclose(output, expected, rtol=tolerance, atol=2e-6)
    repeated, repeated_state = run()
    np.testing.assert_array_equal(output, repeated)
    if keep_state:
        np.testing.assert_allclose(actual_state, expected_state, rtol=1e-5, atol=2e-6)
        np.testing.assert_array_equal(actual_state, repeated_state)
    if has_state:
        np.testing.assert_array_equal(state.numpy(), snapshots[-1])


def test_gated_delta_declines_unsupported_inputs():
    q = jt.ones((1, 1, 2, 4), dtype="float32")
    g = jt.zeros((1, 1, 2), dtype="float32").stop_grad()
    assert try_gated_delta_decode(q, q, q, g, g) is None
    q.stop_grad()
    assert try_gated_delta_decode(q, q, q, g, g, q) is None
    assert try_gated_delta_decode(q, q, q, g, g, output_final_state=0) is None
    with jt.runtime.scope(use_cuda=0):
        assert try_gated_delta_decode(q.cpu(), q.cpu(), q.cpu(), g.cpu(), g.cpu()) is None


# ========================================================================
# test_rocm_rnn_inference.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library, get_library_ops
from jittor._runtime.dispatch import select_kernel



def _require_miopen():
    if not hasattr(get_library_ops("hipblas"), "miopen_rnn_inference"):
        pytest.skip("optional MIOpen development library not present")
    assert hasattr(get_library("hipblas"), "miopen_rnn_inference_available")


def _rnn_oracle(mode, x, params, h0, c0):
    # Float64 NumPy from the FP32 fixtures, independently of the selected graph.
    x = x.astype("float64")
    hn, cn = [], []
    sigmoid = lambda v: 1 / (1 + np.exp(-v))
    for layer, (wi, wh, bi, bh) in enumerate(params):
        wi, wh = wi.astype("float64"), wh.astype("float64")
        h = h0[layer].astype("float64")
        c = c0[layer].astype("float64") if c0 is not None else None
        projected = x @ wi.T + bi
        seq = []
        for t in range(x.shape[0]):
            hh = h @ wh.T + bh
            if mode == "LSTM":
                i, f, g, o = np.split(projected[t] + hh, 4, axis=-1)
                c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
                h = sigmoid(o) * np.tanh(c)
            else:
                ir, iz, inn = np.split(projected[t], 3, axis=-1)
                hr, hz, hnn = np.split(hh, 3, axis=-1)
                r, z = sigmoid(ir + hr), sigmoid(iz + hz)
                n = np.tanh(inn + r * hnn)
                h = (1 - z) * n + z * h
            seq.append(h)
        x = np.stack(seq)
        hn.append(h)
        if c is not None:
            cn.append(c)
    return (x, np.stack(hn), np.stack(cn)) if c0 is not None else (x, np.stack(hn))


def _fixtures(mode, layers, bias, batch_first):
    rng = np.random.default_rng(728)
    # Non-square input and distinctive nonzero h0/c0, plus distinct input
    # and hidden gate biases, expose gate swaps or GRU reset-before semantics.
    seq, batch, incoming, hidden = 5, 3, 7, 5
    gates = 4 if mode == "LSTM" else 3
    make = lambda shape, scale: rng.normal(size=shape).astype("float32") * np.float32(scale)
    raw = make((seq, batch, incoming), 0.7)
    h0 = make((layers, batch, hidden), 0.3)
    c0 = make((layers, batch, hidden), 0.4) if mode == "LSTM" else None
    model = getattr(jt.nn, mode)(incoming, hidden, layers, bias=bias,
                                  batch_first=batch_first).eval()
    params = []
    for layer in range(layers):
        width = incoming if layer == 0 else hidden
        wi = make((gates*hidden, width), 0.25)
        wh = make((gates*hidden, hidden), 0.25)
        bi = make((gates*hidden,), 0.1) if bias else np.zeros((gates*hidden,), "float32")
        bh = make((gates*hidden,), 0.2) if bias else np.zeros((gates*hidden,), "float32")
        getattr(model, f"weight_ih_l{layer}").assign(jt.array(wi))
        getattr(model, f"weight_hh_l{layer}").assign(jt.array(wh))
        if bias:
            getattr(model, f"bias_ih_l{layer}").assign(jt.array(bi))
            getattr(model, f"bias_hh_l{layer}").assign(jt.array(bh))
        params.append((wi, wh, bi, bh))
    return model, raw, h0, c0, params


def _check(model, raw, h0, c0, params, mode, batch_first):
    # The batch-first input starts contiguous but RNNBase permutes before
    # dispatch; the provider must explicitly handle the resulting layout.
    x = jt.array(raw.transpose(1, 0, 2).copy() if batch_first else raw)
    state = jt.array(h0)
    hx = (state, jt.array(c0)) if c0 is not None else state
    time_major = x.permute(1, 0, 2) if batch_first else x
    selected = select_kernel("rnn", time_major, hx, model, tuple(model.parameters()))
    assert selected is not None and selected.__name__ == "_rnn_inference"
    y, last = model(x, hx)
    outputs = (y, *last) if c0 is not None else (y, last)
    refs = list(_rnn_oracle(mode, raw, params, h0, c0))
    if batch_first:
        refs[0] = refs[0].transpose(1, 0, 2)
    for out, ref in zip(outputs, refs):
        out.sync()
        assert out.location() == "device" and not out.requires_grad
        assert jt.core.dispatch_context([out])[0] == "rocm"
        np.testing.assert_allclose(out.numpy(), ref, rtol=1e-3, atol=1e-4)
    return outputs[0].numpy().copy()


@pytest.mark.parametrize("mode", ["LSTM", "GRU"])
@pytest.mark.parametrize("layers,bias,batch_first", [(1, True, False), (2, True, True),
                                                     (1, False, True)])
def test_miopen_rnn_output_and_final_states(mode, layers, bias, batch_first):
    _require_miopen()
    with jt.no_grad():
        model, raw, h0, c0, params = _fixtures(mode, layers, bias, batch_first)
        _check(model, raw, h0, c0, params, mode, batch_first)


@pytest.mark.parametrize("mode", ["LSTM", "GRU"])
def test_miopen_rnn_repack_updated_parameter_same_geometry(mode):
    _require_miopen()
    with jt.no_grad():
        model, raw, h0, c0, params = _fixtures(mode, 2, True, True)
        first = _check(model, raw, h0, c0, params, mode, True)
        wi, wh, bi, bh = params[0]
        # Same geometry and parameter object, changed contents. A stale packed
        # weight cache would pass the first call and fail this one.
        wi = (wi * np.float32(0.6) + np.float32(0.1)).astype("float32")
        model.weight_ih_l0.assign(jt.array(wi))
        params[0] = (wi, wh, bi, bh)
        second = _check(model, raw, h0, c0, params, mode, True)
        assert np.max(np.abs(first - second)) > 1e-3


@pytest.mark.parametrize("mode", ["LSTM", "GRU"])
def test_miopen_rnn_rejects_grad_training_and_unsupported_modes(mode):
    _require_miopen()
    model, raw, h0, c0, params = _fixtures(mode, 1, True, False)
    x = jt.array(raw)
    hx = (jt.array(h0), jt.array(c0)) if c0 is not None else jt.array(h0)
    def select(m, value=x, state=hx):
        return select_kernel("rnn", value, state, m, tuple(m.parameters()))
    with jt.flag_scope(no_grad=0):
        assert select(model) is None
        y, _ = model(x, hx)
        grad = jt.grad(y.sum(), x)
        grad.sync()
        assert grad.location() == "device" and np.isfinite(grad.numpy()).all()
    with jt.no_grad():
        model.train()
        assert select(model) is None
        model.eval()
        assert select(model) is not None
        model.dropout = 0.1
        assert select(model) is None
        model.dropout = 0.0
        model.bidirectional = True
        assert select(model) is None
        model.bidirectional = False
        model.proj_size = 2
        assert select(model) is None
        model.proj_size = 0
        assert select(model, x.float16()) is None
        with jt.flag_scope(amp_reg=jt.amp_flags.prefer16):
            assert select(model) is None


@pytest.mark.parametrize('dynamic_mask', [False, True])
def test_rocm_guarded_causal_mask_graph_replay(dynamic_mask):
    from jittor.nn.functional.attention import causal_mask_rewrite
    require_hcu()
    length = 512
    verdicts = []

    def step(q, k, v, keep):
        mask = (jt.index((length, length), 0) >= jt.index((length, length), 1))
        mask = mask.reshape((1, 1, length, length))
        if dynamic_mask:
            mask = mask & keep.reshape((1, 1, 1, length))
        else:
            positions = jt.arange(length).reshape((1, length))
            joined = jt.concat([positions[:, :1] - 1, positions], dim=-1)
            groups = jt.cumsum((joined[:, 1:] - joined[:, :-1] != 1).int64(), -1)
            mask = mask & (groups.reshape((1, 1, length, 1)) == groups.reshape((1, 1, 1, length)))
        causal = causal_mask_rewrite(q, k, mask, False)
        verdicts.append(causal)
        return _scaled_dot_product_attention(q, k, v, attn_mask=None if causal else mask,
            is_causal=causal, allow_reduced_precision=True)

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        cap = jt.capture_step(step, record=True)
        try:
            for i in range(5):
                args = [jt.randn((1, 2, length, 32)).bfloat16() for _ in range(3)]
                keep = jt.array(np.arange(length) < (length if i < 2 else length // 2))
                expected = step(*args, keep).float32().numpy()
                verdicts.clear()
                result = cap(*args, keep)
                result.sync()
                assert result.location() == 'device'
                np.testing.assert_allclose(result.float32().numpy(), expected, rtol=.03, atol=.025)
                if i == 1:
                    assert verdicts == [not dynamic_mask]
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()
