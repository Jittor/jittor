"""Torch-compat ROCm attention, SDPA, causal/GQA, RNN, and rotary expression tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_torch_rocm_triton_causal.py
# ========================================================================

from unittest import mock
import numpy as np
import pytest
import jittor as jt
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import triton_causal
from jittor._runtime.dispatch import registered_kernel, override_kernel
from jittor._runtime.backend_libraries import get_library, get_library_ops
from jittor.compat.torch.installers.nn import attention as torch_attention

DOMAIN = 'nn.fused_attention'


def require_hcu():
    if get_library('hipblas').rocm_triton_causal_arch(jt.current_device())!='gfx928':
        pytest.skip('Validated HCU gfx928 device required')
    if triton_causal._compiler_state() is None:
        pytest.skip('Optional vendor HCU Triton 3.8 unavailable')


@pytest.mark.parametrize('length',[1024,2048,3072,4096])
def test_public_default_and_explicit_math_policy(length):
    require_hcu()
    rng=np.random.default_rng(232)
    raw=rng.normal(size=(1,length,3,1,128)).astype(np.float32)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled):
        base=torch.tensor(raw,device='cuda',dtype=torch.bfloat16)
        q,k,v=base.permute(2,0,3,1,4).unbind(0)
        saved=base.float().cpu().numpy().copy()
        call=lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
        torch_attention._NATIVE_LAST_FUSED[0]=None
        with mock.patch.object(triton_causal,'inference',wraps=triton_causal.inference) as provider:
            y=call();y.sync()
            assert provider.call_count>=1
        assert torch_attention._NATIVE_LAST_FUSED[0] is not None
        assert y.location()=='device' and jt.core.dispatch_context([y])[0]=='rocm'
        assert y.dtype==torch.bfloat16 and not y.requires_grad
        actual=y.float().cpu().numpy().copy()
        # Calling the explicit math path cannot use this reduced-precision
        # fused kernel even when its default dispatch signature is cached.
        with sdpa_kernel(SDPBackend.MATH), mock.patch.object(triton_causal,'inference',side_effect=AssertionError('fused provider reached')):
            expected=call().float().cpu().numpy().copy()
        np.testing.assert_allclose(actual,expected,rtol=.02,atol=.008)
        np.testing.assert_array_equal(base.float().cpu().numpy(),saved)
        # User registry overrides still own the fused domain; no hidden
        # benchmark shortcut or stale route can bypass their selection.
        calls=[]
        original=registered_kernel(DOMAIN,'rocm')
        def traced(*args,**kwargs):
            calls.append(True);return original(*args,**kwargs)
        with override_kernel(DOMAIN,'rocm',traced,supports=triton_causal.supported):
            observed=call();observed.sync()
        assert calls
        np.testing.assert_array_equal(observed.float().cpu().numpy(),actual)
        # Change the current input values with the same geometry/cached binary.
        v2=v.clone();v2.zero_()
        z=torch.nn.functional.scaled_dot_product_attention(q,k,v2,is_causal=True)
        z.sync()
        np.testing.assert_array_equal(z.float().cpu().numpy(),0.)
        np.testing.assert_array_equal(y.float().cpu().numpy(),actual)


def test_flash_only_policy_not_claimed_and_unsupported_short_shape():
    # This implementation registers the default fused provider, not the
    # explicit FLASH_ATTENTION-only loader. Do not silently answer that API
    # with math or imply a validated external FlashAttention dependency.
    q=torch.ones((1,1,128,128),device='cuda',dtype=torch.bfloat16)
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION), \
            mock.patch.object(torch_attention,'_try_flash_scaled_dot_product_attention',return_value=None), \
            mock.patch.object(triton_causal,'inference',side_effect=AssertionError('unexpected fused provider')):
        with pytest.raises(RuntimeError,match='No available kernel'):
            torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0), \
            mock.patch.object(triton_causal,'inference',side_effect=AssertionError('short shape unexpectedly fused')):
        out=torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)
        out.sync();assert out.location()=='device'
        np.testing.assert_array_equal(out.float().cpu().numpy(),1.)


@pytest.mark.parametrize('length',[2048,4096])
def test_public_long_gqa_default_explicit_scale_and_strict_math(length):
    require_hcu()
    import math
    rng=np.random.default_rng(433)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled):
        # Same compact head pattern as decoder prefill, no Python repeat.
        q=torch.tensor(rng.normal(size=(1,16,length,128)).astype(np.float32),device='cuda',dtype=torch.bfloat16)
        k,v=[torch.tensor(rng.normal(size=(1,8,length,128)).astype(np.float32),device='cuda',dtype=torch.bfloat16) for _ in range(2)]
        scale=128.**-0.5  # same default as model callers, differing by one FP64 ULP
        def call(a=q,b=k,c=v):
            return torch.nn.functional.scaled_dot_product_attention(a,b,c,is_causal=True,enable_gqa=True,scale=scale)
        calls=[]
        inference=triton_causal.inference_gqa
        def trace(a,b,c,*args,**kwargs):
            assert kwargs.get('allow_reduced_precision') is True
            assert tuple(b.shape)==tuple(c.shape)==(1,8,length,128)
            calls.append(True)
            return inference(a,b,c,*args,**kwargs)
        with mock.patch.object(triton_causal,'inference_gqa',side_effect=trace):
            output=call();output.sync()
            assert calls
        assert output.location()=='device' and output.dtype==torch.bfloat16 and not output.requires_grad
        # Independently evaluate all heads at a short query prefix without
        # materializing a full repeated-head reference scores matrix.
        sample=output[:,:,:16].float().cpu().numpy()
        aq,bk,cv=(t[:,:,:16].float().cpu().numpy() for t in (q,k,v))
        for h in range(16):
            score=(aq[0,h].astype(np.float64)*scale)@bk[0,h//2].astype(np.float64).T
            score[np.triu_indices(16,1)]=-np.inf
            p=np.exp(score-score.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
            np.testing.assert_allclose(sample[0,h],p@cv[0,h//2].astype(np.float64),rtol=.02,atol=.008)
        with sdpa_kernel(SDPBackend.MATH), mock.patch.object(triton_causal,'inference_gqa',side_effect=AssertionError('compact fused path reached by MATH')):
            # For strict policy test the same supported length with one head
            # group, preserving memory and avoiding model-scale math replay.
            expected=call(q[:,:2],k[:,:1],v[:,:1]);expected.sync()
            np.testing.assert_allclose(expected.float().cpu().numpy(),output[:,:2].float().cpu().numpy(),rtol=.02,atol=.008)
        # The GQA selector must honor the caller's registered override.
        domain='nn.fused_attention_gqa'; overrides=[]
        original=registered_kernel(domain,'rocm')
        def replaced(*args,**kwargs):
            overrides.append(True);return original(*args,**kwargs)
        with override_kernel(domain,'rocm',replaced,supports=triton_causal.supported_gqa):
            observed=call();observed.sync()
        assert overrides
        np.testing.assert_array_equal(observed.float().cpu().numpy(),output.float().cpu().numpy())


@pytest.mark.parametrize('length,dim',[(769,64),(1101,64),(1024,128)])
def test_public_noncausal_default_and_math_policy(length,dim):
    require_hcu()
    rng=np.random.default_rng(892)
    raw=rng.normal(size=(1,length,3,2,dim)).astype(np.float32)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled):
        base=torch.tensor(raw,device='cuda',dtype=torch.bfloat16)
        q,k,v=base.permute(2,0,3,1,4).unbind(0);saved=base.float().cpu().numpy().copy()
        call=lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v)
        with mock.patch.object(triton_causal,'inference',wraps=triton_causal.inference) as provider:
            output=call();output.sync();assert provider.call_count>=1
        assert output.location()=='device' and jt.core.dispatch_context([output])[0]=='rocm'
        assert output.dtype==torch.bfloat16 and not output.requires_grad
        actual=output.float().cpu().numpy().copy()
        with sdpa_kernel(SDPBackend.MATH), mock.patch.object(triton_causal,'inference',side_effect=AssertionError('fused provider reached')):
            expected=call().float().cpu().numpy().copy()
        np.testing.assert_allclose(actual,expected,rtol=.02,atol=.008)
        np.testing.assert_array_equal(base.float().cpu().numpy(),saved)
        # Registry override wins even if the automatic route was cached.
        original=registered_kernel(DOMAIN,'rocm');calls=[]
        def traced(*args,**kwargs):
            calls.append(True);return original(*args,**kwargs)
        with override_kernel(DOMAIN,'rocm',traced,supports=triton_causal.supported):
            repeated=call();repeated.sync()
        assert calls;np.testing.assert_array_equal(repeated.float().cpu().numpy(),actual)
        # Input values, including the last partially tiled key, are not cached.
        new_v=v.clone();new_v.zero_()
        new_out=torch.nn.functional.scaled_dot_product_attention(q,k,new_v);new_out.sync()
        np.testing.assert_array_equal(new_out.float().cpu().numpy(),0.)
        np.testing.assert_array_equal(output.float().cpu().numpy(),actual)


@pytest.mark.parametrize('length,keys,dim,dtype', [
    (1024, 512, 72, torch.bfloat16), (1103, 415, 128, torch.float16),
])
def test_public_compact_cross_attention_and_math_dispatch(length, keys, dim, dtype):
    require_hcu()
    rng = np.random.default_rng(714)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, amp_reg=jt.amp_flags.disabled):
        q, k, v = [torch.tensor(rng.normal(0, .5, (1, n, 4, dim)).astype('float32'),
                               device='cuda', dtype=dtype).transpose(1, 2)
                   for n in (length, keys, keys)]
        with mock.patch.object(triton_causal, 'inference', wraps=triton_causal.inference) as provider:
            result = torch.nn.functional.scaled_dot_product_attention(q, k, v).sync()
            assert provider.called
        assert result.location() == 'device' and jt.core.dispatch_context([result])[0] == 'rocm'
        assert result.dtype == dtype and not result.requires_grad
        assert result.transpose(1, 2).is_contiguous()
        with sdpa_kernel(SDPBackend.MATH), mock.patch.object(
                triton_causal, 'inference', side_effect=AssertionError('fused provider reached')):
            expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        np.testing.assert_allclose(result.float().cpu().numpy(), expected.float().cpu().numpy(),
                                   rtol=.02, atol=.002)


def test_noncausal_explicit_flash_policy_is_not_claimed():
    q=torch.ones((1,1,769,64),device='cuda',dtype=torch.bfloat16)
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION), \
            mock.patch.object(torch_attention,'_try_flash_scaled_dot_product_attention',return_value=None), \
            mock.patch.object(triton_causal,'inference',side_effect=AssertionError('unexpected fused provider')):
        with pytest.raises(RuntimeError,match='No available kernel'):
            torch.nn.functional.scaled_dot_product_attention(q,q,q)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('length,dim',[(512,40),(1024,80),(1536,48),(769,40)])
def test_noncausal_aligned_padded_head_specialization(dtype,length,dim):
    require_hcu()
    rng=np.random.default_rng(553)
    raw=rng.standard_normal((1,length,3,2,dim),dtype=np.float32)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled):
        base=torch.tensor(raw,device='cuda',dtype=dtype)
        q,k,v=base.permute(2,0,3,1,4).unbind(0)
        actual=triton_causal.inference(q,k,v,allow_reduced_precision=True)
        assert actual is not None
        actual.sync()
        assert actual.location()=='device' and jt.core.dispatch_context([actual])[0]=='rocm'
        actual_array=actual.float().cpu().numpy().copy()
        with sdpa_kernel(SDPBackend.MATH):
            reference=torch.nn.functional.scaled_dot_product_attention(q,k,v)
            reference.sync()
        np.testing.assert_allclose(actual_array,reference.float().cpu().numpy(),rtol=.02,atol=.008)
        # The same public call and tile order with runtime dimensions is an
        # independent baseline for non-finite propagation and cache identity.
        make=triton_causal._artifact
        def runtime_geometry(dim_tile,dtype,visit,causal,aligned_length,exact_dim,
                             static_dim,static_group,cache_root,token_heads=0,token_output=False,
                             key_length=0):
            return make(dim_tile,dtype,visit,causal,0,False,0,0,cache_root,
                        token_heads=token_heads,token_output=token_output,key_length=0)
        q2=q.contiguous().clone();k2=k.contiguous().clone();v2=v.contiguous().clone()
        q2[0,0,0,0]=float('inf'); k2[0,1,-1,0]=float('nan'); v2[0,0,1,1]=float('-inf')
        actual2=triton_causal.inference(q2,k2,v2,allow_reduced_precision=True)
        actual2.sync()
        with mock.patch.object(triton_causal,'_artifact',side_effect=runtime_geometry):
            baseline=triton_causal.inference(q2,k2,v2,allow_reduced_precision=True)
            baseline.sync()
        a,b=actual2.float().cpu().numpy(),baseline.float().cpu().numpy()
        np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
        np.testing.assert_array_equal(np.isposinf(a),np.isposinf(b))
        np.testing.assert_array_equal(np.isneginf(a),np.isneginf(b))
        np.testing.assert_allclose(a,b,rtol=.02,atol=.008,equal_nan=True)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_noncausal_padded_head_offset_storage_and_extreme_nonfinite(dtype):
    require_hcu()
    rng=np.random.default_rng(814)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled):
        shape=(1,2,512,40);size=int(np.prod(shape))
        def tensor():
            storage=torch.tensor(rng.standard_normal(size+1,dtype=np.float32),device='cuda',dtype=dtype)
            return storage[1:].reshape(shape)
        q,k,v=(tensor() for _ in range(3))
        q[0,0,0,:]=100.;k[0,0,2,:]=-100.;v[0,0,2,1]=float('inf')
        actual=triton_causal.inference(q,k,v,allow_reduced_precision=True)
        assert actual is not None
        actual.sync()
        make=triton_causal._artifact
        def runtime_geometry(dim_tile,dtype,visit,causal,aligned_length,exact_dim,
                             static_dim,static_group,cache_root,token_heads=0,token_output=False,
                             key_length=0):
            return make(dim_tile,dtype,visit,causal,0,False,0,0,cache_root,
                        token_heads=token_heads,token_output=token_output,key_length=0)
        with mock.patch.object(triton_causal,'_artifact',side_effect=runtime_geometry):
            base=triton_causal.inference(q,k,v,allow_reduced_precision=True);base.sync()
        aa,bb=actual.float().cpu().numpy(),base.float().cpu().numpy()
        np.testing.assert_array_equal(np.isnan(aa),np.isnan(bb))
        np.testing.assert_array_equal(np.isposinf(aa),np.isposinf(bb))
        np.testing.assert_array_equal(np.isneginf(aa),np.isneginf(bb))
        np.testing.assert_allclose(aa,bb,rtol=.02,atol=.008,equal_nan=True)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_noncausal_padded_head_grouped_query(dtype):
    require_hcu()
    rng=np.random.default_rng(644)
    length,dim=512,48
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled):
        q=torch.tensor(rng.standard_normal((2,length,6,dim),dtype=np.float32),device='cuda',dtype=dtype).transpose(1,2)
        k,v=[torch.tensor(rng.standard_normal((2,length,2,dim),dtype=np.float32),device='cuda',dtype=dtype).transpose(1,2) for _ in range(2)]
        actual=triton_causal.inference_gqa(q,k,v,allow_reduced_precision=True)
        assert actual is not None
        actual.sync()
        with sdpa_kernel(SDPBackend.MATH):
            ref=torch.nn.functional.scaled_dot_product_attention(q,k,v,enable_gqa=True);ref.sync()
        assert actual.location()=='device' and jt.core.dispatch_context([actual])[0]=='rocm'
        np.testing.assert_allclose(actual.float().cpu().numpy(),ref.float().cpu().numpy(),rtol=.02,atol=.008)


@pytest.mark.parametrize('shape',[(1,8,197,64),(2,8,129,32),(2,8,256,16)])
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_short_strided_attention_matches_fp64_and_math(shape,dtype):
    require_hcu()
    b,h,l,d=shape
    rng=np.random.default_rng(185)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled,backend_fallback='error'):
        # Offset storage and distinct per-operand strides, in the same runtime
        # geometry artifact. QKV from a combined projection and separate V.
        raw=torch.tensor(rng.normal(size=(b,l+1,3,h,d)).astype(np.float32),device='cuda',dtype=dtype)
        q,k,v=raw[:,1:].permute(2,0,3,1,4).unbind(0)
        v=v.contiguous()
        base=raw.float().cpu().numpy().copy()
        actual=triton_causal.inference(q,k,v,allow_reduced_precision=True)
        assert actual is not None
        # Ordinary eager retains the explicit materialization boundary for
        # device submission. The replay test below covers the raw views.
        node=actual
        for _ in range(5):
            if node._producer_name() == 'hipblas_triton_causal':
                break
            inputs=node._inputs()
            assert len(inputs)==1
            node=inputs[0]
        assert node._producer_name()=='hipblas_triton_causal'
        assert all(t._storage_is_contiguous() for t in node._inputs()[:3])
        actual.sync()
        assert jt.core.dispatch_context([actual])[0]=='rocm' and actual.location()=='device'
        assert actual.dtype==dtype and not actual.requires_grad
        assert tuple(actual.stride())==(l*h*d,d,h*d,1)
        qa,ka,va=[t.float().cpu().numpy().astype(np.float64) for t in (q,k,v)]
        score=(qa/np.sqrt(d))@ka.swapaxes(-1,-2)
        ex=np.exp(score-score.max(-1,keepdims=True));expected=(ex/ex.sum(-1,keepdims=True))@va
        a=actual.float().cpu().numpy()
        np.testing.assert_allclose(a,expected,rtol=.025,atol=.008)
        torch_attention._NATIVE_LAST_FUSED[0]=None
        with mock.patch.object(triton_causal,'inference',wraps=triton_causal.inference) as provider:
            y=torch.nn.functional.scaled_dot_product_attention(q,k,v);y.sync()
            assert provider.called
        np.testing.assert_array_equal(y.float().cpu().numpy(),a)
        with sdpa_kernel(SDPBackend.MATH),mock.patch.object(triton_causal,'inference',side_effect=AssertionError('fused path for strict math')):
            reference=torch.nn.functional.scaled_dot_product_attention(q,k,v);reference.sync()
        np.testing.assert_allclose(a,reference.float().cpu().numpy(),rtol=.025,atol=.008)
        np.testing.assert_array_equal(raw.float().cpu().numpy(),base)
        for opts in ({'allow_reduced_precision':False},{'is_causal':True},{'scale':.3}, {'dropout_p':.1}, {'attn_mask':torch.ones((1,1,1,l),dtype=torch.bool,device='cuda')}):
            assert not triton_causal.supported(q,k,v,**{'allow_reduced_precision':True,**opts})


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_short_strided_attention_nonfinite_and_underflow(dtype):
    require_hcu()
    shape=(1,8,197,64)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled,backend_fallback='error'):
        q,k=[torch.zeros(shape,device='cuda',dtype=dtype) for _ in range(2)]
        v=torch.ones(shape,device='cuda',dtype=dtype)
        q[0,0,10,0]=float('nan');k[0,1,-1,0]=float('nan');v[0,2,-1,0]=float('nan');v[0,3,-1,0]=float('inf')
        out=triton_causal.inference(q,k,v,allow_reduced_precision=True);assert out is not None
        z=out.float().cpu().numpy().copy()
        assert np.isnan(z[0,0,10]).all() and np.isnan(z[0,1]).all()
        assert np.isnan(z[0,2,:,0]).all() and np.isposinf(z[0,3,:,0]).all()
        np.testing.assert_array_equal(z[0,2:4,:,1:],1.)
        # Underflowed FP16 unnormalized softmax weights times Inf are visible
        # as NaN; BF16 has enough exponent range for these finite scores.
        q.zero_();k.zero_();v.fill_(1)
        q[...,0]=8.;k[:,:,:-1,0]=30.;v[:,:,-1,0]=float('inf')
        y=triton_causal.inference(q,k,v,allow_reduced_precision=True);assert y is not None
        z=y.float().cpu().numpy()
        if dtype==torch.float16:assert np.isnan(z[...,0]).all()
        else:assert np.isposinf(z[...,0]).all()
        np.testing.assert_allclose(z[...,1:],1.,atol=.001,rtol=.001)


def test_short_stride_trait_preserves_direct_long_native_op():
    require_hcu()
    from jittor._runtime.backend_libraries import get_library_ops
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled,backend_fallback='error'):
        b,h,l,d=1,2,512,32
        raw=torch.randn((b,l,3,h,d),device='cuda',dtype=torch.bfloat16)
        q,k,v=raw.permute(2,0,3,1,4).unbind(0)
        args=triton_causal._artifact(d,'bfloat16',64,False,l,True,0,1,triton_causal._cache_root(jt.flags.cache_path))
        assert args is not None
        path,name,bm,warps,shared=args
        direct=get_library_ops('hipblas').hipblas_triton_causal(q,k,v,path,name,l,h,1,bm,warps,shared,False)
        direct.sync()
        normal=triton_causal.inference(q,k,v,allow_reduced_precision=True);normal.sync()
        np.testing.assert_array_equal(direct.float().cpu().numpy(),normal.float().cpu().numpy())


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_short_strided_attention_replay_uses_live_packed_inputs(dtype):
    require_hcu()
    from jittor._runtime import step_capture
    rng=np.random.default_rng(22)
    b,h,l,d=2,8,129,32
    captured=[]
    def compute(raw):
        q,k,v=raw[:,1:].permute(2,0,3,1,4).unbind(0)
        out=triton_causal.inference(q,k,v,allow_reduced_precision=True)
        if step_capture.tracing() or step_capture.active():
            node=out
            for _ in range(5):
                if node._producer_name()=='hipblas_triton_causal':break
                args=node._inputs();assert len(args)==1
                node=args[0]
            assert node._producer_name()=='hipblas_triton_causal'
            captured.append([tuple(t._storage_strides()) for t in node._inputs()[:3]])
            assert captured[-1]==[tuple(t._storage_strides()) for t in (q,k,v)]
        return out
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled,backend_fallback='error'):
        fn=jt.capture_step(compute,record=False)
        try:
            for i in range(7):
                x=torch.tensor(rng.normal(size=(b,l+1,3,h,d)).astype(np.float32),device='cuda',dtype=dtype)
                y=fn(x);y.sync()
                assert y.location()=='device' and jt.core.dispatch_context([y])[0]=='rocm'
                q,k,v=x[:,1:].permute(2,0,3,1,4).unbind(0)
                expected=triton_causal.inference(q,k,v,allow_reduced_precision=True);expected.sync()
                np.testing.assert_allclose(y.float().cpu().numpy(),expected.float().cpu().numpy(),atol=.008,rtol=.025)
            assert fn.stats['replayed']>0 and fn.refused is None and captured
        finally:
            fn.invalidate()


@pytest.mark.parametrize('batch,length,heads,dim,dtype', [
    (1, 769, 8, 64, torch.bfloat16),
    (2, 512, 6, 80, torch.float16),
    (1, 576, 5, 88, torch.bfloat16),
])
@pytest.mark.parametrize('layout', ['token_major', 'offset', 'mixed'])
def test_public_noncausal_packed_token_major_matches_dense(batch, length, heads, dim, dtype, layout):
    require_hcu()
    rng = np.random.default_rng(191)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, amp_reg=jt.amp_flags.disabled):
        operands = []
        for i in range(3):
            raw = rng.standard_normal((batch + (layout == 'offset'), length, heads, dim), dtype=np.float32)
            raw[-1, -1, 0, :3] = [np.nan, -np.inf, np.inf]
            tensor = torch.tensor(raw, device='cuda', dtype=dtype)
            if layout == 'offset':
                tensor = tensor[1:]
            tensor = tensor.permute(0, 2, 1, 3)
            if layout == 'mixed' and i == 1:
                tensor = tensor.contiguous()
            operands.append(tensor)
        if layout == 'offset':
            assert all(tensor._storage_offset() > 0 for tensor in operands)
        expected = torch.nn.functional.scaled_dot_product_attention(*(t.contiguous() for t in operands))
        with mock.patch.object(triton_causal, '_artifact', wraps=triton_causal._artifact) as artifact:
            output = torch.nn.functional.scaled_dot_product_attention(*operands)
            node=output
            for _ in range(5):
                if node._producer_name()=='hipblas_triton_causal':break
                inputs=node._inputs();assert len(inputs)==1
                node=inputs[0]
            assert node._producer_name()=='hipblas_triton_causal'
            output.sync()
        assert artifact.call_args.kwargs['token_heads'] == (heads if layout == 'token_major' else 0)
        assert artifact.call_args.kwargs['token_output'] == (layout == 'token_major')
        assert output.location() == 'device' and jt.core.dispatch_context([output])[0] == 'rocm'
        if layout == 'token_major':
            assert tuple(output.stride())==(length*heads*dim, dim, heads*dim, 1)
            assert not output.is_contiguous() and output.transpose(1,2).is_contiguous()
        else:
            assert output.is_contiguous()
        actual = output.float().cpu().numpy()
        reference = expected.float().cpu().numpy()
        np.testing.assert_array_equal(actual, reference)
        zero = reference == 0
        np.testing.assert_array_equal(np.signbit(actual[zero]), np.signbit(reference[zero]))


def test_dense_hcu_artifact_packs_strided_operands_at_native_boundary():
    require_hcu()
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, amp_reg=jt.amp_flags.disabled):
        length, heads, dim = 513, 4, 64
        generator = np.random.default_rng(436)
        arrays = [generator.standard_normal((1, length, heads, dim), dtype=np.float32) for _ in range(3)]
        inputs = [torch.tensor(array, dtype=torch.bfloat16, device='cuda').transpose(1, 2)
                  for array in arrays]
        dense = [tensor.contiguous() for tensor in inputs]
        root = triton_causal._cache_root(jt.flags.cache_path)
        path, name, bm, warps, shared = triton_causal._artifact(dim, 'bfloat16', 64, False, 0,
                                                               True, 0, 0, root)
        native = get_library_ops('hipblas').hipblas_triton_causal
        def run(operands):
            output = native(*operands, path, name, length, heads, 1, bm, warps, shared, False)
            assert jt.core.dispatch_context([output])[0] == 'rocm'
            return output.float().cpu().numpy()
        np.testing.assert_array_equal(run(inputs), run(dense))


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_packed_token_output_replay_snapshots_and_native_default(dtype):
    require_hcu()
    rng=np.random.default_rng(163)
    b,h,l,d=2,4,513,32
    def compute(q,k,v):
        result=torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1,2) for x in (q,k,v)))
        # Keep the token-backed layout inside both eager and captured graphs.
        # The StepCapture readout contract independently densifies exposed
        # strided results when it snapshots them for the caller.
        assert tuple(result.stride())==(l*h*d,d,h*d,1)
        assert result.transpose(1,2).reshape(b,l,h*d).is_contiguous()
        return result
    def reference(*inputs):
        return torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1,2).contiguous() for x in inputs))
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled,backend_fallback='error'):
        raw=[torch.tensor(rng.normal(size=(b,l,h,d)).astype(np.float32),dtype=dtype,device='cuda') for _ in range(3)]
        before=[x.float().cpu().numpy().copy() for x in raw]
        refs=reference(*raw);expected=refs.float().cpu().numpy().copy()
        root=triton_causal._cache_root(jt.flags.cache_path)
        path,name,bm,warps,shared=triton_causal._artifact(d,str(dtype).split('.')[-1],64,False,0,True,0,0,root,token_heads=h)
        native=get_library_ops('hipblas').hipblas_triton_causal
        head = native(*(x.transpose(1,2) for x in raw),path,name,l,h,1,bm,warps,shared,False,False,True)
        assert head.is_contiguous() and tuple(head.shape)==(b,h,l,d)
        np.testing.assert_array_equal(head.float().cpu().numpy(),expected)
        y=compute(*raw);y.sync()
        assert tuple(y.stride())==(l*h*d,d,h*d,1)
        assert y.transpose(1,2).reshape(b,l,h*d).is_contiguous()
        for x,old in zip(raw,before):np.testing.assert_array_equal(x.float().cpu().numpy(),old)
        np.testing.assert_array_equal(y.float().cpu().numpy(),expected)
        raw[2].zero_()
        after=compute(*raw);after.sync()
        np.testing.assert_array_equal(after.float().cpu().numpy(),0.)
        np.testing.assert_array_equal(y.float().cpu().numpy(),expected)
        def compute_rows(q,k,v):
            return compute(q,k,v).transpose(1,2).reshape(b,l,h*d)
        fn=jt.capture_step(compute_rows,record=False)
        saved=[]
        try:
            for _ in range(7):
                xs=[torch.tensor(rng.normal(size=(b,l,h,d)).astype(np.float32),dtype=dtype,device='cuda') for _ in range(3)]
                result=fn(*xs);result.sync()
                assert result.is_contiguous()
                assert result.location()=='device' and jt.core.dispatch_context([result])[0]=='rocm'
                actual=result.float().cpu().numpy().copy()
                expected=reference(*xs).transpose(1,2).reshape(b,l,h*d).float().cpu().numpy().copy()
                np.testing.assert_array_equal(actual,expected)
                saved.append((result,expected))
            assert fn.stats['replayed']>0 and fn.refused is None
            for result,expected in saved:np.testing.assert_array_equal(result.float().cpu().numpy(),expected)
        finally:fn.invalidate()


# ========================================================================
# test_torch_rocm_sdpa_math.py
# ========================================================================

from contextlib import nullcontext
from unittest import mock
import numpy as np
import pytest
import jittor as jt
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import override_kernel
from jittor.compat.torch.installers.nn import attention as torch_attention

_SDPA_MATH_DOMAIN="nn.math_attention.inference"


@pytest.mark.parametrize("explicit_math",[False,True])
@pytest.mark.parametrize("masked",[False,True])
def test_public_math_provider_packed_qkv_preserves_rounding(explicit_math,masked):
    from jittor.backends.rocm.kernels import sdpa_math
    rng=np.random.default_rng(719)
    raw=rng.normal(size=(2,49,3,3,8)).astype("float32")
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled):
        base=torch.tensor(raw,device="cuda",dtype=torch.float16)
        q,k,v=base.permute(2,0,3,1,4).unbind(0)
        bias=torch.tensor(rng.normal(0,.1,(1,3,49,49)).astype("float32"),device="cuda") if masked else None
        call=lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        with sdpa_kernel(SDPBackend.MATH) if explicit_math else nullcontext():
            with override_kernel(_SDPA_MATH_DOMAIN,"rocm",None):
                expected=call().float().cpu().numpy().copy()
            # Assert actual use of the math provider, not merely matching
            # outputs via the previous math fallback. It must not claim a
            # fused kernel or FlashAttention hit.
            torch_attention._NATIVE_LAST_FUSED[0]=None
            with mock.patch.object(sdpa_math,"inference",wraps=sdpa_math.inference) as provider:
                actual=call();actual.sync()
                assert provider.call_count==1
            assert torch_attention._NATIVE_LAST_FUSED[0] is None
            assert actual.device.type=="cuda" and actual.location()=="device"
            assert actual.dtype==torch.float16 and not actual.requires_grad
            np.testing.assert_allclose(actual.float().cpu().numpy(),expected,rtol=.002,atol=.002)


def test_explicit_flash_only_does_not_use_math_provider():
    from jittor.backends.rocm.kernels import sdpa_math
    q=torch.ones((1,1,3,8),device="cuda",dtype=torch.float32)
    # An explicit, unavailable flash-only route must fail, not silently
    # dispatch through the new math backend. Mock just the loader result,
    # since no external flash package is needed for this policy contract.
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION), \
            mock.patch.object(torch_attention,"_try_flash_scaled_dot_product_attention",return_value=None), \
            mock.patch.object(sdpa_math,"inference",side_effect=AssertionError("math provider reached")):
        with pytest.raises(RuntimeError,match="No available kernel"):
            torch.nn.functional.scaled_dot_product_attention(q,q,q)


@pytest.mark.parametrize("explicit_math,dtype", [(True,torch.bfloat16),(False,torch.float32)])
def test_causal_math_query_tiles_preserve_dtype_and_policy(explicit_math,dtype):
    from jittor.backends.rocm.kernels import sdpa_math
    rng=np.random.default_rng(720)
    raw=rng.normal(size=(2,257,3,3,8)).astype("float32")
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0,amp_reg=jt.amp_flags.disabled):
        base=torch.tensor(raw,device="cuda",dtype=dtype)
        q,k,v=base.permute(2,0,3,1,4).unbind(0)
        call=lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
        policy=sdpa_kernel(SDPBackend.MATH) if explicit_math else nullcontext()
        # Explicit MATH must not consult the optional flash loader at all.
        # Default FP32 exercises the normal loader-miss route without requiring
        # any optional packages; optional reduced-precision providers are not
        # part of this strict opmath test.
        flash=mock.patch.object(torch_attention,"_try_flash_scaled_dot_product_attention",
            side_effect=AssertionError("explicit MATH consulted flash loader")) if explicit_math else \
            mock.patch.object(torch_attention,"_try_flash_scaled_dot_product_attention",return_value=None)
        with policy,flash:
            with override_kernel(_SDPA_MATH_DOMAIN,"rocm",None):
                expected=call().float().cpu().numpy().copy()
            torch_attention._NATIVE_LAST_FUSED[0]=None
            with mock.patch.object(sdpa_math,"inference",wraps=sdpa_math.inference) as provider:
                actual=call();actual.sync()
                assert provider.call_count==1
            assert torch_attention._NATIVE_LAST_FUSED[0] is None
        assert actual.device.type=="cuda" and actual.location()=="device"
        assert actual.dtype==dtype and not actual.requires_grad
        assert tuple(actual.shape)==(2,3,257,8)
        rtol,atol=(.008,.004) if dtype==torch.bfloat16 else (2e-5,3e-6)
        np.testing.assert_allclose(actual.float().cpu().numpy(),expected,rtol=rtol,atol=atol)


# ========================================================================
# test_torch_rocm_single_query_attention.py
# ========================================================================

from unittest import mock
import numpy as np
import pytest
import jittor as jt
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from _helpers.rocm import native_rocm, assert_torch_rocm_tensor
from jittor.backends.rocm.kernels import single_query_attention as provider
from jittor._runtime.dispatch import select_kernel



def _narrow(a):
    return torch.tensor(a.astype('float32'), device='cuda', dtype=torch.bfloat16)


def _fp64_attention(q,k,v,mask):
    q,k,v=[t.float().cpu().numpy().astype('float64') for t in (q,k,v)]
    repeats=q.shape[1]//k.shape[1]
    k,v=[np.repeat(t,repeats,axis=1) for t in (k,v)]
    scores=(q/np.sqrt(q.shape[-1]))@k.swapaxes(-1,-2)
    if mask is not None:
        m=mask.float().cpu().numpy()
        scores+=np.where(m,-0.,-np.inf) if mask.dtype==torch.bool else m
    with np.errstate(invalid='ignore',divide='ignore'):
        peak=scores.max(axis=-1,keepdims=True)
        exp=np.exp(scores-np.where(np.isinf(peak),0.,peak))
        den=exp.sum(axis=-1,keepdims=True)
        result=(exp/np.where(den>0,den,1.))@v
    return result


@pytest.mark.parametrize('h,hk,length,dim,kind', [(16,8,129,128,'none'),(4,1,1,64,'none'),
    (4,2,255,128,'bool'),(4,4,65,64,'float32'),(4,2,512,128,'bfloat16')])
def test_single_query_public_math_and_live_operands(h,hk,length,dim,kind):
    if provider._device_arch(jt.current_device())!='gfx928':
        pytest.skip('Validated gfx928 device required')
    rng=np.random.default_rng(920)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0):
        q=_narrow(rng.normal(size=(2,h,1,dim)))
        # Read a real outer-transpose view; the original storage must stay unchanged.
        k,v=[_narrow(rng.normal(size=(2,length,hk,dim))).transpose(1,2) for _ in range(2)]
        mask=None
        if kind=='bool':
            values=rng.random((2,1,1,length))>.5;values[0]=False
            mask=torch.tensor(values,device='cuda')
        elif kind!='none':
            raw=rng.normal(size=(1,h,1,length)).astype('float32');raw[:,0,:,:]=-np.inf
            mask=torch.tensor(raw,device='cuda',dtype=getattr(torch,kind))
        def call():
            return torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                is_causal=False,enable_gqa=h!=hk,scale=dim**-.5)
        with mock.patch.object(provider,'inference',wraps=provider.inference) as used:
            y=call();assert_torch_rocm_tensor(y);assert used.call_count>=1
        assert y.dtype==torch.bfloat16 and not y.requires_grad
        wanted=_fp64_attention(q,k,v,mask)
        saved=y.float().cpu().numpy().copy()
        np.testing.assert_allclose(saved,wanted,rtol=.005,atol=2e-4)
        with sdpa_kernel(SDPBackend.MATH),mock.patch.object(provider,'inference',side_effect=AssertionError('fused under MATH')):
            strict=call().float().cpu().numpy()
        np.testing.assert_allclose(strict,saved,rtol=.011,atol=.002)
        v.zero_();observed=call();assert_torch_rocm_tensor(observed)
        np.testing.assert_array_equal(observed.float().cpu().numpy(),0.)
        np.testing.assert_array_equal(y.float().cpu().numpy(),saved)


def test_grouped_single_query_cached_route_uses_live_inputs_and_registry(monkeypatch):
    if provider._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('Validated gfx928 device required')
    from jittor.compat.torch.installers.nn import attention

    # Keep this test independent of the process's existing route cache.
    monkeypatch.setattr(attention, '_ROUTES', {})
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        q = torch.ones((2, 6, 1, 32), device='cuda', dtype=torch.bfloat16)
        k = torch.ones((2, 2, 19, 32), device='cuda', dtype=q.dtype)
        v = torch.ones_like(k)

        def call():
            result = torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)
            assert_torch_rocm_tensor(result)
            return result.float().cpu().numpy()

        np.testing.assert_array_equal(call(), 1.)
        assert attention._ROUTES
        with mock.patch.object(attention, '_peel_attention_qkv_views',
                               side_effect=AssertionError('grouped route must not peel QKV')):
            v.fill_(3)
            np.testing.assert_array_equal(call(), 3.)
        with override_kernel('nn.fused_attention_gqa', 'rocm', lambda q, k, v, **kw: q * 5):
            np.testing.assert_array_equal(call(), 5.)
        np.testing.assert_array_equal(call(), 3.)


def test_masked_nonfinite_single_query():
    if provider._device_arch(jt.current_device())!='gfx928':
        pytest.skip('Validated gfx928 device required')
    length=129;dim=128
    q=np.ones((1,4,1,dim),np.float32);k=np.zeros((1,4,length,dim),np.float32);v=np.ones_like(k)
    # Masked QK NaN stays NaN; zero probability times +/-Inf must not be skipped.
    k[0,0,4,3]=np.nan;v[0,1,7,0]=np.inf;v[0,2,9,0]=-np.inf
    with torch.no_grad():
        q,k,v=(_narrow(a) for a in (q,k,v))
        mask=torch.zeros((1,1,1,length),dtype=torch.bool,device='cuda')
        y=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        assert_torch_rocm_tensor(y)
        actual=y.float().cpu().numpy();assert np.isnan(actual[0,0]).all()
        assert np.isnan(actual[0,1,0,0]) and np.isnan(actual[0,2,0,0])
        np.testing.assert_array_equal(actual[0,1:,0,1:],0.)
        np.testing.assert_array_equal(actual[0,3],0.)


def test_single_query_bounds_and_precision_policy():
    with torch.no_grad():
        q=torch.ones((2,4,1,128),device='cuda',dtype=torch.bfloat16)
        k=torch.ones((2,2,17,128),device='cuda',dtype=torch.bfloat16)
        opts=dict(allow_reduced_precision=True,enable_gqa=True)
        for kwargs in ({'dropout_p':.1},{'is_causal':True},{'scale':.2},
                       {'allow_reduced_precision':False},{'enable_gqa':False},
                       {'attn_mask':torch.ones((17,),device='cuda',dtype=torch.bool)}):
            assert not provider.supported(q,k,k,**{**opts,**kwargs})
        assert not provider.supported(q.double(),k.double(),k.double(),**opts)
        long_k=torch.ones((2,2,4097,128),device='cuda',dtype=torch.bfloat16)
        assert not provider.supported(q,long_k,long_k,**opts)
        assert not provider.supported(torch.cat((q,q),2),k,k,**opts)
    assert not provider.supported(q,k,k,**opts)


def test_single_query_captured_inputs_and_mask_values():
    if provider._device_arch(jt.current_device())!='gfx928':
        pytest.skip('Validated gfx928 device required')
    rng=np.random.default_rng(630)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0):
        def step(q,k,v,mask):
            return torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,enable_gqa=True)
        compiled=torch.compile(step,mode='reduce-overhead')
        pool=[]
        for _ in range(3):
            q=_narrow(rng.normal(size=(1,4,1,64)))
            k,v=[_narrow(rng.normal(size=(1,2,79,64))) for _ in range(2)]
            mask=torch.tensor(rng.random((1,1,1,79))>.2,device='cuda')
            pool.append((q,k,v,mask))
        saved=[]
        for i in range(6):
            args=pool[i%3];y=compiled(*args);assert_torch_rocm_tensor(y)
            actual=y.float().cpu().numpy().copy()
            np.testing.assert_allclose(actual,_fp64_attention(*args),rtol=.006,atol=.0002)
            saved.append((y,actual))
        assert compiled.stats['replayed']>0
        for y,reference in saved:np.testing.assert_array_equal(y.float().cpu().numpy(),reference)


def test_unmasked_fused_dot_applies_scale_after_accumulation():
    if provider._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('Validated gfx928 device required')
    # A finite unscaled dot overflows. Scaling the query first would produce
    # finite scores and a different output classification on the fused route.
    q = np.zeros((1, 1, 1, 128), np.float32)
    k = np.zeros((1, 1, 17, 128), np.float32)
    q[..., 0] = np.finfo('float32').max * np.float32(.995)
    k[:, :, 0, 0] = 4.
    with torch.no_grad():
        query, key = _narrow(q), _narrow(k)
        value = torch.ones_like(key)
        out = torch.nn.functional.scaled_dot_product_attention(query, key, value)
        assert_torch_rocm_tensor(out)
        assert np.isnan(out.float().cpu().numpy()).all()


# ========================================================================
# test_torch_rocm_general_attention.py
# ========================================================================

import math
from unittest import mock

import jittor as jt
import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from jittor.backends.rocm.kernels import triton_causal, single_query_attention
from _helpers.rocm import native_rocm, assert_torch_rocm_tensor



def require_gfx928():
    if triton_causal._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('Requires gfx928 SDPA traversal semantics')


@pytest.mark.parametrize('dtype,length,dim,group,first', [
    (torch.float16, 777, 23, 3, 448),
    (torch.bfloat16, 1303, 59, 4, 256),
    (torch.float16, 1039, 91, 2, 448),
    (torch.bfloat16, 2393, 119, 3, 384),
])
def test_odd_causal_tiles_compact_groups_and_math_policy(dtype,length,dim,group,first):
    require_gfx928()
    if triton_causal._compiler_state() is None:
        pytest.skip('Requires optional HCU Triton compiler')
    rng = np.random.default_rng(9401+dim)
    b, hk = 2, 2
    q,k,v = [torch.tensor(rng.normal(0,.3,(b,length,h,dim)).astype('float32'), device='cuda',dtype=dtype).transpose(1,2)
             for h in (hk*group,hk,hk)]
    def call(q,k,v):
        return torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0):
        with mock.patch.object(triton_causal,'inference_gqa',wraps=triton_causal.inference_gqa) as used:
            out=call(q,k,v); assert_torch_rocm_tensor(out); assert used.call_count
        row=np.array([0,63,64,127,128,length//2,length-1]); actual=out.float().cpu().numpy()
        qa,ka,va=[t.float().cpu().numpy().astype('float64') for t in (q,k,v)]
        for batch in range(b):
            for h in range(hk*group):
                score=qa[batch,h,row]@ka[batch,h//group].T/math.sqrt(dim)
                score[np.arange(length)[None,:]>row[:,None]]=-np.inf
                prob=np.exp(score-score.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
                np.testing.assert_allclose(actual[batch,h,row],prob@va[batch,h//group],rtol=.02,atol=.005)
        with sdpa_kernel(SDPBackend.MATH), mock.patch.object(triton_causal,'inference_gqa',side_effect=AssertionError('fused path under MATH')):
            strict = call(q[:1,:group],k[:1,:1],v[:1,:1]); assert_torch_rocm_tensor(strict)
            np.testing.assert_allclose(actual[:1,:group,row],strict.float().cpu().numpy()[:,:,row],rtol=.02,atol=.005)
        # Native fused HCU kernels visit the full logical tile including its masked keys.
        shape=(b,hk,length,dim); raw=np.ones(shape,dtype='float32');raw[0,0,454,0]=np.inf
        v=torch.tensor(raw,device='cuda',dtype=dtype)
        out=call(torch.zeros_like(q),torch.zeros_like(k),v).float().cpu().numpy()
        np.testing.assert_array_equal(out[0,:group,:first,0],1.)
        assert np.isnan(out[0,:group,first:454,0]).all() and np.isposinf(out[0,:group,454:,0]).all()
        np.testing.assert_array_equal(out[1],1.)


@pytest.mark.parametrize('dtype,dim,length,mask_type',[(torch.float16,79,597,'bool'),(torch.bfloat16,189,673,'none'),(torch.float32,39,281,'float')])
def test_single_query_partial_channel_group_and_masks(dtype,dim,length,mask_type):
    require_gfx928(); rng=np.random.default_rng(dim)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        q,k,v=[torch.tensor(rng.normal(0,.3,(2,h,n,dim)).astype('float32'),dtype=dtype,device='cuda') for h,n in ((6,1),(2,length),(2,length))]
        mask=None
        if mask_type=='bool':
            values=rng.random((2,1,1,length))>.5; values[0]=False
            mask=torch.tensor(values,dtype=torch.bool,device='cuda')
        elif mask_type=='float':
            mask=torch.tensor(rng.normal(0,.2,(1,6,1,length)).astype('float32'),device='cuda')
        def call():return torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,enable_gqa=True)
        with mock.patch.object(single_query_attention,'inference',wraps=single_query_attention.inference) as used:
            out=call();assert used.call_count;assert_torch_rocm_tensor(out)
        assert out.dtype==dtype
        with sdpa_kernel(SDPBackend.MATH), mock.patch.object(single_query_attention,'inference',side_effect=AssertionError('fused path under MATH')):
            ref=call()
        np.testing.assert_allclose(out.float().cpu().numpy(),ref.float().cpu().numpy(),rtol=.01,atol=.002)


def test_nonunit_channel_stride_uses_math_traversal():
    require_gfx928()
    with torch.no_grad():
        base=torch.zeros((1,2,641,118),device='cuda',dtype=torch.bfloat16)
        q=base[...,::2]
        assert q._storage_strides()[-1] == 2
        k=base[...,:59].contiguous()
        assert not triton_causal.supported(q,k,k,is_causal=True,allow_reduced_precision=True)


# ========================================================================
# test_torch_rocm_keep_mask_attention.py
# ========================================================================

from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from _helpers.rocm import assert_torch_rocm_tensor
from jittor.backends.rocm.kernels import sdpa_math



@pytest.mark.parametrize('dtype,b,h,nq,nk,mask_shape', [
    (torch.float32, 2, 3, 17, 53, (2, 3, 17, 53)),
    (torch.float16, 2, 3, 11, 269, (1, 1, 11, 269)),
    (torch.bfloat16, 2, 3, 19, 513, (2, 1, 1, 513)),
    (torch.float32, 1, 2, 13, 2048, (1, 2, 13, 1)),
])
def test_dense_keep_mask_matches_composite(dtype, b, h, nq, nk, mask_shape):
    rng = np.random.default_rng(719)
    q, k, v = [torch.tensor(rng.normal(0, .4, shape).astype(np.float32),
                            device='cuda', dtype=dtype)
               for shape in [(b, h, nq, 13), (b, h, nk, 13), (b, h, nk, 7)]]
    data = rng.uniform(size=mask_shape) > .7
    data[0, 0, 0, :] = False
    # Start from a strided mask with unrelated values between selected columns.
    strided = np.ones((*mask_shape[:-1], 2 * mask_shape[-1]), dtype=bool)
    strided[..., ::2] = data
    mask = torch.tensor(strided, device='cuda')[..., ::2]

    def apply():
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'), sdpa_kernel(SDPBackend.MATH):
        with patch.object(sdpa_math, 'inference', wraps=sdpa_math.inference) as provider:
            actual = apply()
            assert provider.call_count == 1
        assert_torch_rocm_tensor(actual)
        from jittor.nn.functional.attention import _composite
        expected = _composite(q, k, v, mask, 0.0, False, 13 ** -.5,
                              str(dtype).split('.')[-1])
        assert actual.dtype == expected.dtype == dtype
        a, e = [t.float().cpu().numpy() for t in (actual, expected)]
    np.testing.assert_allclose(a, e, rtol=4e-3, atol=2e-3)
    np.testing.assert_array_equal(a[0, 0, 0], np.zeros(7, np.float32))


@pytest.mark.parametrize('nonfinite', [float('nan'), float('inf')])
def test_keep_mask_ignores_masked_qk_and_retains_full_pv(nonfinite):
    q = torch.ones((1, 2, 3, 4), device='cuda')
    k = torch.ones((1, 2, 5, 4), device='cuda')
    k[..., 3, 0] = nonfinite
    v = torch.ones((1, 2, 5, 3), device='cuda')
    v[..., 3, 2] = nonfinite
    mask = torch.tensor([[[[True, True, True, False, True], [False] * 5,
                           [True, True, True, True, True]]]], device='cuda')
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'), sdpa_kernel(SDPBackend.MATH):
        with patch.object(sdpa_math, 'inference', wraps=sdpa_math.inference) as provider:
            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            assert provider.call_count == 1
        assert_torch_rocm_tensor(actual)
        from jittor.nn.functional.attention import _composite
        expected = _composite(q, k, v, mask, 0.0, False, .5, 'float32')
        a, e = [t.cpu().numpy() for t in (actual, expected)]
    np.testing.assert_allclose(a, e, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_array_equal(a[0, :, 0, :2], 1.)
    np.testing.assert_array_equal(a[0, :, 1, :2], 0.)
    assert np.isnan(a[0, :, 0, 2]).all()


def test_keep_mask_preserves_finite_sentinel_below_visible_scores():
    q = torch.full((1, 1, 2, 2), -2e30, device='cuda')
    k = torch.ones((1, 1, 3, 2), device='cuda')
    v = torch.tensor([[[[1.], [7.], [15.]]]], device='cuda')
    mask = torch.tensor([[[[True, False, True], [False, False, False]]]], device='cuda')
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'), sdpa_kernel(SDPBackend.MATH):
        with patch.object(sdpa_math, 'inference', wraps=sdpa_math.inference) as provider:
            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=.5)
            assert provider.call_count == 1
        assert_torch_rocm_tensor(actual)
        from jittor.nn.functional.attention import _composite
        expected = _composite(q, k, v, mask, 0.0, False, .5, 'float32')
        a, e = [t.cpu().numpy() for t in (actual, expected)]
    np.testing.assert_array_equal(a, e)
    np.testing.assert_array_equal(a.reshape(-1), [8., 0.])


# ========================================================================
# test_torch_rocm_boolean_training_attention.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.rocm.kernels import attention_rows

_BOOL_ATTN_DOMAIN = 'nn.math_attention.training'


def _bool_attn_provider(enabled, hits):
    def run(*args, **kwargs):
        hits.append(True)
        return attention_rows.training(*args, **kwargs) if enabled else None
    return override_kernel(_BOOL_ATTN_DOMAIN, 'rocm', run, supports=attention_rows.supported)


def require_device():
    if not torch.cuda.is_available():
        pytest.skip('HIP device required')


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('kind', ['batch', 'row', 'key', 'strided', 'causal'])
def test_boolean_training_mask_matches_composite(dtype, kind):
    require_device()
    rng = np.random.default_rng(15)
    qshape, kshape, vshape = (2, 4, 127, 19), (2, 4, 131, 19), (2, 4, 131, 23)
    xs = [rng.normal(0., .15, s).astype('float32') for s in (qshape, kshape, vshape)]
    cot = rng.normal(0., .2, (2, 4, 127, 23)).astype('float32')
    mshape = {'batch': (2, 1, 127, 131), 'row': (127, 131), 'key': (131,),
              'strided': (131, 127), 'causal': (1, 4, 127, 131)}[kind]
    keep = rng.random(mshape) > .35
    if kind == 'strided':
        keep[:, 0] = False
    elif kind == 'key':
        keep[:] = False
    else:
        keep[..., 0, :] = False

    def execute(enabled):
        q, k, v = [torch.tensor(x, dtype=dtype, device='cuda', requires_grad=True) for x in xs]
        mask = torch.tensor(keep, dtype=torch.bool, device='cuda')
        if kind == 'strided':
            mask = mask.T
        dy = torch.tensor(cot, dtype=dtype, device='cuda')
        hits = []
        with _bool_attn_provider(enabled, hits), sdpa_kernel(SDPBackend.MATH):
            if kind == 'causal':
                with pytest.raises(RuntimeError, match='is_causal'):
                    torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=True)
                y = jt.nn.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=True)
            else:
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                                     is_causal=False)
            grads = torch.autograd.grad(y, (q, k, v), grad_outputs=dy)
        assert hits == [True]
        assert all(t.location() == 'device' for t in (y.sync(), *(g.sync() for g in grads)))
        return [t.detach().float().cpu().numpy().copy() for t in (y, *grads)]

    with jt.flag_scope(auto_graph_replay=0), forbid_backend_fallbacks():
        got, expected = execute(True), execute(False)
        rtol = 3e-4 if dtype == torch.float32 else .008
        for a, b in zip(got, expected):
            np.testing.assert_allclose(a, b, rtol=rtol, atol=3e-5)
        # All-masked rows/entire masks cannot acquire nonzero output with
        # finite values. The fully masked key case tests every row.
        if kind == 'key':
            assert not np.any(got[0])


def test_boolean_training_mask_preserves_nonfinite_and_hvp():
    require_device()
    rng = np.random.default_rng(391)
    shape = (1, 8, 128, 9)
    raw = [rng.normal(0, .1, shape).astype('float32') for _ in range(3)]
    mask = rng.random((1, 1, 128, 128)) > .3
    mask[..., 0, :] = False
    dy = rng.normal(0, .2, shape).astype('float32')
    vectors = [rng.normal(0, .1, shape).astype('float32') for _ in range(3)]

    def run(enabled, exceptional):
        arrays = [x.copy() for x in raw]
        if exceptional:
            arrays[1][0, 0, 3, 0] = np.nan
            arrays[2][0, 2, 5, 0] = np.inf
        qkv = tuple(torch.tensor(x, device='cuda', requires_grad=True) for x in arrays)
        keep = torch.tensor(mask, device='cuda')
        hits = []
        with _bool_attn_provider(enabled, hits), sdpa_kernel(SDPBackend.MATH):
            y = torch.nn.functional.scaled_dot_product_attention(*qkv, attn_mask=keep)
            grads = torch.autograd.grad(y, qkv, grad_outputs=torch.tensor(dy, device='cuda'),
                                        create_graph=True)
            products = sum((g * torch.tensor(v, device='cuda')).sum()
                           for g, v in zip(grads, vectors))
            hessian = () if exceptional else torch.autograd.grad(products, qkv)
        assert hits == [True]
        return [t.detach().float().cpu().numpy().copy() for t in (y, *grads, *hessian)]

    with jt.flag_scope(auto_graph_replay=0), forbid_backend_fallbacks():
        for exceptional in (False, True):
            for a, b in zip(run(True, exceptional), run(False, exceptional)):
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                np.testing.assert_allclose(a, b, rtol=3e-4, atol=3e-5, equal_nan=True)


@pytest.mark.parametrize('layout', ['dense', 'interleaved'])
def test_boolean_training_mask_is_live_across_executor_replay(layout):
    require_device()
    rng = np.random.default_rng(13)
    shape = (2, 4, 128, 11) if layout == 'dense' else (2, 128, 4, 11)
    raw = [rng.normal(0, .15, shape).astype('float32') for _ in range(3)]
    masks = [rng.random((2, 1, 128, 128)) > .35 for _ in range(8)]
    masks[4][:] = False
    masks[5][:] = True

    def trajectory(captured):
        params = [torch.nn.Parameter(torch.tensor(a, device='cuda')) for a in raw]
        opt = torch.optim.AdamW(params, lr=.0005, weight_decay=.01, fused=True)
        def step(mask):
            qkv = params if layout == 'dense' else [x.transpose(1, 2) for x in params]
            y = torch.nn.functional.scaled_dot_product_attention(*qkv, attn_mask=mask)
            loss = y.square().mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            return loss.detach()
        hist = []
        hits = []
        f = torch.compile(step, mode='reduce-overhead') if captured else step
        try:
            with _bool_attn_provider(captured, hits), sdpa_kernel(SDPBackend.MATH):
                for mask in masks:
                    hist.append(f(torch.tensor(mask, device='cuda')).item())
            assert hits
            if captured:
                assert f.stats['replayed'] >= 3, (f.stats, f.refused)
        finally:
            if captured:
                f.invalidate()
        return np.array(hist), *[x.detach().cpu().numpy().copy() for x in params]

    with forbid_backend_fallbacks():
        for a, b in zip(trajectory(True), trajectory(False)):
            np.testing.assert_allclose(a, b, rtol=3e-4, atol=3e-6)


@pytest.mark.parametrize('scale', [1.0, .125, -2.25])
@pytest.mark.parametrize('channels', [17, 64])
def test_fp32_strided_pack_matches_explicit_scaled_products(scale, channels):
    require_device()
    rng = np.random.default_rng(991)
    shape = (2, 128, 4, channels)
    raw = [rng.normal(0, .15, shape).astype('float32') for _ in range(4)]
    keep = rng.random((2, 1, 128, 128)) > .25
    keep[1, :, 3, :] = False
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0), forbid_backend_fallbacks():
        q,k,v,dy = [torch.tensor(a, device='cuda').transpose(1, 2) for a in raw]
        mask = torch.tensor(keep, device='cuda')
        assert not q._storage_is_contiguous() and not dy._storage_is_contiguous()
        # Exercise both tiled products and in-place FP32 gradient scaling,
        # with and without the optional device mask.
        for m in (None,mask):
            a,b,qs,ks = attention_rows._operands(q,k,scale)
            expected = attention_rows._compute(a,b,v,None,False,m)
            expected_grads = attention_rows._compute(a,b,v,dy,False,m)
            expected_grads = (expected_grads[0]*qs, expected_grads[1]*ks, expected_grads[2])
            output = attention_rows._packed_compute(q,k,v,None,False,scale,m)
            grads = attention_rows._packed_compute(q,k,v,dy,False,scale,m)
            for x,y in zip((*output,*grads),(*expected,*expected_grads)):
                np.testing.assert_allclose(x.detach().float().cpu().numpy(),
                                           y.detach().float().cpu().numpy(),rtol=3e-4,atol=3e-5)


# ========================================================================
# test_torch_rocm_training_attention_scores.py
# ========================================================================

from contextlib import nullcontext
import numpy as np
import pytest
import jittor as jt
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import override_kernel
from jittor.backends.rocm.kernels import attention_rows

_SCORES_ATTN_DOMAIN='nn.math_attention.training'


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('math_only',[False,True])
def test_training_attention_default_and_explicit_math(dtype, math_only):
    rng=np.random.default_rng(52)
    raw=rng.normal(size=(2,128,3,4,16)).astype(np.float32)/4
    seed=rng.normal(size=(2,4,128,16)).astype(np.float32)
    def run(candidate):
        x=torch.tensor(raw,dtype=dtype,device='cuda',requires_grad=True)
        dy=torch.tensor(seed,dtype=dtype,device='cuda')
        q,k,v=x.permute(2,0,3,1,4).unbind(0)
        calls=[]
        def wrapped(*args,**kw):
            calls.append(True)
            return attention_rows.training(*args,**kw) if candidate else None
        with override_kernel(_SCORES_ATTN_DOMAIN,'rocm',wrapped,supports=attention_rows.supported), \
             (sdpa_kernel(SDPBackend.MATH) if math_only else nullcontext()):
            y=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
            (y*dy).sum().backward()
        assert calls==[True]
        y.sync(); x.grad.sync()
        assert y.location()==x.grad.location()=='device' and y.dtype==x.grad.dtype==dtype
        return y.float().cpu().numpy(),x.grad.float().cpu().numpy()
    with jt.flag_scope(auto_graph_replay=0):
        for a,b in zip(run(True),run(False)):
            rtol=1e-4 if dtype==torch.float32 else .008
            np.testing.assert_allclose(a,b,rtol=rtol,atol=1e-5)


@pytest.mark.parametrize('queries,keys,dim,value_dim', [(163,1093,19,31), (1531,47,289,271)])
def test_strict_rectangular_rows_full_forward_and_backward(queries,keys,dim,value_dim):
    rng=np.random.default_rng(921)
    shapes=[(1,2,queries,dim),(1,2,keys,dim),(1,2,keys,value_dim)]
    raw=[rng.normal(0,.2,shape).astype('float32') for shape in shapes]
    upstream=rng.normal(0,.2,(1,2,queries,value_dim)).astype('float32')
    def run(enabled):
        q,k,v=[torch.tensor(a,device='cuda',requires_grad=True) for a in raw]
        calls=[]
        def wrapped(*args,**kw):
            calls.append(True)
            return attention_rows.training(*args,**kw) if enabled else None
        with sdpa_kernel(SDPBackend.MATH), override_kernel(_SCORES_ATTN_DOMAIN,'rocm',wrapped,supports=attention_rows.supported):
            y=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
            dy=torch.tensor(upstream,device='cuda')
            grads=torch.autograd.grad(y,(q,k,v),grad_outputs=dy)
        assert calls==[True]
        return [t.detach().cpu().numpy().copy() for t in (y,*grads)]
    for actual,ref in zip(run(True),run(False)):
        np.testing.assert_allclose(actual,ref,rtol=3e-4,atol=3e-5)


# ========================================================================
# test_torch_rocm_rnn_inference.py
# ========================================================================

from unittest import mock

import jittor as jt
import numpy as np
import pytest
import torch
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import override_kernel



@pytest.mark.parametrize("mode", ["LSTM", "GRU"])
def test_torch_batch_first_default_state_rnn_provider(mode):
    if not hasattr(get_library_ops("hipblas"), "miopen_rnn_inference"):
        pytest.skip("optional MIOpen development library not present")
    from jittor.backends.rocm.kernels import recurrent
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        model = getattr(torch.nn, mode)(7, 5, num_layers=2, batch_first=True).cuda().eval()
        raw = np.random.default_rng(396).normal(size=(3, 5, 7)).astype("float32")
        x = torch.tensor(raw, device="cuda")
        # No explicit hx: verify the benchmark's default zero-state route.
        # The independent analytic oracle is exercised by the native test.
        with override_kernel("rnn", "rocm", None):
            y, state = model(x)
            expected = [out.cpu().numpy().copy() for out in
                        ((y, *state) if mode == "LSTM" else (y, state))]
        with mock.patch.object(recurrent, "inference", wraps=recurrent.inference) as provider:
            y, state = model(x)
            outputs = (y, *state) if mode == "LSTM" else (y, state)
            for out, ref in zip(outputs, expected):
                out.sync()
                assert isinstance(out, torch.Tensor) and out.device.type == "cuda"
                assert out.location() == "device" and not out.requires_grad
                np.testing.assert_allclose(out.cpu().numpy(), ref, atol=1e-4, rtol=1e-3)
        assert provider.call_count == 1


# ========================================================================
# test_torch_rocm_rotary_expression.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
import torch

from _helpers.rocm import assert_torch_rocm_tensor




def rotary_products(x, cosine, sine, reverse=False):
    width = x.shape[-1] // 2
    prefix, suffix = x[..., :width], x[..., width:]
    if reverse:
        rotated = torch.cat((-prefix, suffix), dim=-1)
    else:
        rotated = torch.cat((-suffix, prefix), dim=-1)
    return x * cosine, rotated * sine


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('case', ['suffix', 'vector', 'middle_broadcast', 'different_slices'])
def test_compositional_rotary_matches_materialized_products(dtype, case):
    shape = (2, 3, 193, 134)
    coefficient_shape = {'suffix': (193, 134), 'vector': (134,),
                         'middle_broadcast': (2, 1, 193, 134),
                         'different_slices': (193, 134)}[case]
    rng = np.random.default_rng(4)

    def tensor(extents):
        values = rng.standard_normal(extents, dtype=np.float32)
        values.reshape(-1)[:6] = np.array([0., -0., np.nan, -np.inf, np.inf, -1.], dtype=np.float32)
        result = torch.tensor(values, device='cuda', dtype=dtype)
        result.sync()
        return result

    with jt.flag_scope(auto_graph_replay=0, use_cuda=1), torch.no_grad():
        x, cosine, sine = tensor(shape), tensor(coefficient_shape), tensor(coefficient_shape)
        reversed_slices = case == 'different_slices'
        p, q = rotary_products(x, cosine, sine, reverse=reversed_slices)
        actual = p + q
        assert (actual._producer_name() == 'code') == (case in ('suffix', 'vector', 'middle_broadcast'))
        assert_torch_rocm_tensor(actual)
        got = actual.float().cpu().numpy()
        p.sync()
        q.sync()
        expected = (p + q).float().cpu().numpy()
        np.testing.assert_array_equal(got, expected)
        zeros = expected == 0
        np.testing.assert_array_equal(np.signbit(got[zeros]), np.signbit(expected[zeros]))


def test_compositional_rotary_keeps_gradient_edges():
    shape = (2, 3, 193, 134)
    with jt.flag_scope(auto_graph_replay=0, use_cuda=1), torch.enable_grad():
        x = (torch.ones(shape, device='cuda', dtype=torch.bfloat16) * 0.5).requires_grad_()
        cosine = torch.full((134,), 2.0, dtype=torch.bfloat16, device='cuda')
        sine = torch.full((134,), 0.25, dtype=torch.bfloat16, device='cuda')
        p, q = rotary_products(x, cosine, sine)
        out = p + q
        assert out._producer_name() != 'code'
        (grad,) = torch.autograd.grad(out.float().sum(), (x,))
        expected = np.broadcast_to(np.repeat([2.25, 1.75], shape[-1] // 2), shape)
        np.testing.assert_array_equal(grad.float().cpu().numpy(), expected)


@pytest.mark.parametrize('mutation', ['root', 'coefficient', 'slice'])
@pytest.mark.parametrize('timing', ['before_add', 'after_add'])
def test_rotary_uses_pending_operand_snapshots(mutation, timing):
    shape = (2, 3, 193, 134)
    rng = np.random.default_rng(23)
    data = [rng.standard_normal(extents, dtype=np.float32) for extents in (shape, (193, 134), (134,))]

    def run(materialize):
        x, cosine, sine = [torch.tensor(array, dtype=torch.bfloat16, device='cuda') for array in data]
        for value in (x, cosine, sine):
            value.sync()
        prefix, suffix = x[..., :67], x[..., 67:]
        rotation = torch.cat((-suffix, prefix), dim=-1)
        p, q = x * cosine, rotation * sine
        if materialize:
            p.sync()
            q.sync()
        if timing == 'after_add':
            output = p + q
            if materialize:
                output.sync()
        target = {'root': x, 'coefficient': cosine, 'slice': suffix}[mutation]
        target.add_(3)
        if timing == 'before_add':
            output = p + q
        assert_torch_rocm_tensor(output)
        return output.float().cpu().numpy(), x.float().cpu().numpy(), cosine.float().cpu().numpy()

    with jt.flag_scope(auto_graph_replay=0, use_cuda=1), torch.no_grad():
        actual = run(materialize=False)
        expected = run(materialize=True)
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('physical_shape,reverse,expected_hit', [
    ((2, 193, 3, 134), False, True),
    ((1, 257, 4, 128), False, True),
    ((2, 193, 3, 134), True, False),
])
def test_pending_token_major_rotary_uses_same_rounding(dtype, physical_shape, reverse, expected_hit):
    rng = np.random.default_rng(165)
    data = rng.standard_normal(physical_shape, dtype=np.float32)
    data.reshape(-1)[:6] = [0., -0., np.nan, -np.inf, np.inf, -1.]
    coeffs = [rng.standard_normal((physical_shape[1], physical_shape[-1]), dtype=np.float32)
              for _ in range(2)]
    with jt.flag_scope(auto_graph_replay=0, use_cuda=1), torch.no_grad():
        base = torch.tensor(data, device='cuda', dtype=dtype)
        cosine,sine = [torch.tensor(a, device='cuda', dtype=dtype) for a in coeffs]
        base.sync(); cosine.sync(); sine.sync()
        # The root is still a pending storage-view transpose of a dense
        # producer, as in projected attention heads; no host read to admit it.
        x = (base * 1.).transpose(1,2)
        assert not x._storage_is_contiguous() and not x._mem_ptr_now
        p,q = rotary_products(x,cosine,sine,reverse=reverse)
        output = p + q
        assert (output._producer_name() == 'code') == expected_hit
        assert_torch_rocm_tensor(output)
        got = output.float().cpu().numpy()
        p.sync(); q.sync()
        expected = (p + q).float().cpu().numpy()
        np.testing.assert_array_equal(got,expected)
        zeros = expected == 0
        np.testing.assert_array_equal(np.signbit(got[zeros]),np.signbit(expected[zeros]))


@pytest.mark.parametrize('mutation', ['root', 'base', 'coefficient', 'slice'])
@pytest.mark.parametrize('timing', ['before_add','after_add'])
def test_pending_token_major_rotary_preserves_operand_snapshots(mutation,timing):
    shape=(1,257,4,128)
    rng=np.random.default_rng(844)
    data=rng.standard_normal(shape,dtype=np.float32)
    coeffs=[rng.standard_normal((257,128),dtype=np.float32),rng.standard_normal((128,),dtype=np.float32)]
    def run(materialize):
        physical=torch.tensor(data,dtype=torch.bfloat16,device='cuda')*1.
        c,s=[torch.tensor(a,dtype=torch.bfloat16,device='cuda') for a in coeffs]
        x=physical.transpose(1,2)
        prefix,suffix=x[..., :64],x[..., 64:]
        rotation=torch.cat((-suffix,prefix),dim=-1)
        p,q=x*c,rotation*s
        if materialize:
            p.sync();q.sync()
        if timing=='after_add':
            y=p+q
            if not materialize:
                assert y._producer_name() == 'code'
            else:
                y.sync()
        target={'root':x,'base':physical,'coefficient':c,'slice':suffix}[mutation]
        target.add_(3)
        if timing=='before_add':y=p+q
        assert_torch_rocm_tensor(y)
        return tuple(t.float().cpu().numpy() for t in (y,x,physical,c))
    with jt.flag_scope(auto_graph_replay=0,use_cuda=1),torch.no_grad():
        actual=run(False);expected=run(True)
        for got,want in zip(actual,expected):
            np.testing.assert_array_equal(got,want)


def test_pending_token_major_rotary_replays_changing_inputs():
    shape=(1,257,4,128)
    rng=np.random.default_rng(318)
    with jt.flag_scope(auto_graph_replay=0,use_cuda=1),torch.no_grad():
        inputs=[]
        expected=[]
        for _ in range(6):
            base=torch.tensor(rng.standard_normal(shape,dtype=np.float32),device='cuda',dtype=torch.bfloat16)
            c,s=[torch.tensor(rng.standard_normal((257,128),dtype=np.float32),device='cuda',dtype=torch.bfloat16)
                 for _ in range(2)]
            inputs.append((base,c,s))
            p,q=rotary_products((base*1.).transpose(1,2),c,s)
            p.sync();q.sync()
            expected.append((p+q).float().cpu().numpy())
        def compute(base,c,s):
            p,q=rotary_products((base*1.).transpose(1,2),c,s)
            return p+q
        step=jt.capture_step(compute,record=False)
        try:
            for args,want in zip(inputs,expected):
                y=step(*args)
                assert_torch_rocm_tensor(y)
                np.testing.assert_array_equal(y.float().cpu().numpy(),want)
            assert step.stats['replayed']>0 and step.refused is None
        finally:
            step.invalidate()


def test_rocm_compiled_causal_metadata_mask_live_inputs():
    require_gfx928()
    if triton_causal._compiler_state() is None:
        pytest.skip('Requires optional HCU Triton compiler')
    length = 512

    def step(q, k, v):
        positions = torch.arange(length, device=q.device).reshape(1, length)
        groups = (torch.diff(positions, prepend=positions[:, :1] - 1) != 1).cumsum(-1)
        mask = (positions[:, :, None] >= positions[:, None, :]) & (groups[:, :, None] == groups[:, None, :])
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        cap = jt.capture_step(step, record=True)
        try:
            with mock.patch.object(triton_causal, 'inference', wraps=triton_causal.inference) as fused:
                for i in range(5):
                    args = [torch.randn((1, 2, length, 32), dtype=torch.bfloat16, device='cuda') for _ in range(3)]
                    ref = torch.nn.functional.scaled_dot_product_attention(*args, is_causal=True)
                    ref = ref.float().cpu().numpy()
                    fused.reset_mock()
                    out = cap(*args)
                    assert_torch_rocm_tensor(out)
                    np.testing.assert_allclose(out.float().cpu().numpy(), ref, rtol=.03, atol=.025)
                    if i == 1:
                        assert fused.call_count > 0
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_rocm_sdpa_autocast_mixed_dtype_and_fused_triton(dtype):
    require_hcu()
    rng = np.random.default_rng(917)
    q_np = rng.normal(size=(1, 2, 1024, 64)).astype(np.float32)
    k_np = rng.normal(size=(1, 2, 1024, 64)).astype(np.float32)
    v_np = rng.normal(size=(1, 2, 1024, 64)).astype(np.float32)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        q_narrow = torch.tensor(q_np, device='cuda', dtype=dtype)
        q_fp32 = torch.tensor(q_np, device='cuda', dtype=torch.float32)
        k_fp32 = torch.tensor(k_np, device='cuda', dtype=torch.float32)
        v_fp32 = torch.tensor(v_np, device='cuda', dtype=torch.float32)
        k_narrow = k_fp32.to(dtype)
        v_narrow = v_fp32.to(dtype)
        with sdpa_kernel(SDPBackend.MATH):
            expected = torch.nn.functional.scaled_dot_product_attention(
                q_narrow, k_narrow, v_narrow, is_causal=True
            ).float().cpu().numpy().copy()

        for q_in in (q_narrow, q_fp32):
            with torch.autocast('cuda', dtype=dtype), \
                    mock.patch.object(triton_causal, 'inference', wraps=triton_causal.inference) as provider:
                out = torch.nn.functional.scaled_dot_product_attention(
                    q_in, k_fp32, v_fp32, is_causal=True
                )
                out.sync()
                assert provider.call_count >= 1
            assert_torch_rocm_tensor(out)
            assert out.dtype == dtype
            np.testing.assert_allclose(out.float().cpu().numpy(), expected, rtol=0.02, atol=0.008)

        # Floating and boolean attn_mask + single-token decode under autocast.
        qd = q_narrow[:, :, :1, :]
        kd = k_fp32[:, :, :64, :]
        vd = v_fp32[:, :, :64, :]
        float_mask = torch.linspace(-0.5, 0.0, 64, device='cuda', dtype=torch.float32).reshape(1, 1, 1, 64)
        bool_mask = torch.ones((1, 1, 1, 64), device='cuda', dtype=torch.bool)
        ref_float_mask = torch.nn.functional.scaled_dot_product_attention(
            qd, kd.to(dtype), vd.to(dtype), attn_mask=float_mask.to(dtype)
        ).float().cpu().numpy().copy()
        ref_bool_mask = torch.nn.functional.scaled_dot_product_attention(
            qd, kd.to(dtype), vd.to(dtype), attn_mask=bool_mask
        ).float().cpu().numpy().copy()
        with torch.autocast('cuda', dtype=dtype):
            out_fm = torch.nn.functional.scaled_dot_product_attention(qd, kd, vd, attn_mask=float_mask)
            out_bm = torch.nn.functional.scaled_dot_product_attention(qd, kd, vd, attn_mask=bool_mask)
        for out_m, ref_m in ((out_fm, ref_float_mask), (out_bm, ref_bool_mask)):
            assert_torch_rocm_tensor(out_m)
            assert out_m.dtype == dtype
            np.testing.assert_allclose(out_m.float().cpu().numpy(), ref_m, rtol=0.02, atol=0.008)


def test_fused_softmax_rejects_over_int32_base_view():
    from jittor.backends.rocm.kernels import fused_softmax_rocm

    with jt.no_grad():
        small_base = jt.empty((1024, 1024), dtype='float16')
        small_view = small_base[:256, :256]
        small_scores = fused_softmax_rocm._Scores((256, 256))
        small_expr = small_scores.emit(small_view, ('r0', 'col'))
        assert [v.id for v in small_scores.inputs] == [small_base.id]
        assert 'unsigned(' in small_expr

        huge_base = jt.empty((65536, 32768), dtype='float16')
        assert huge_base.numel() > 2147483647
        huge_view = huge_base[:256, :256]
        huge_scores = fused_softmax_rocm._Scores((256, 256))
        huge_expr = huge_scores.emit(huge_view, ('r0', 'col'))
        assert [v.id for v in huge_scores.inputs] == [huge_view.id]
        assert 'unsigned(' not in huge_expr


def test_attention_rows_and_sdpa_math_respect_operand_dispatch_context():
    from jittor.backends.rocm.kernels import attention_rows, sdpa_math

    with jt.no_grad(), jt.flag_scope(use_cuda=1, float32_matmul_precision='highest'):
        q_cpu = jt.zeros((16, 8, 256, 64), dtype='float32').cpu()
        assert not attention_rows._short_fp32_rows(q_cpu, q_cpu, q_cpu, False, None)
        ql_cpu = jt.zeros((4, 8, 2048, 64), dtype='float32').cpu()
        assert sdpa_math._large_fp32_tile(ql_cpu, ql_cpu, ql_cpu, 0.125, 1.0) is None
        if get_library('hipblas').rocm_triton_causal_arch(jt.current_device()) == 'gfx928':
            q_dev = jt.zeros((16, 8, 256, 64), dtype='float32')
            assert attention_rows._short_fp32_rows(q_dev, q_dev, q_dev, False, None)
            ql_dev = jt.zeros((4, 8, 2048, 64), dtype='float32')
            assert sdpa_math._large_fp32_tile(ql_dev, ql_dev, ql_dev, 0.125, 1.0) is not None


def test_gated_delta_and_hard_activation_bind_rocm_code_backend():
    from jittor.backends.rocm.kernels import gated_delta, hard_activation

    seen_backends = []
    real_code = jt.code

    def traced_code(*args, **kwargs):
        seen_backends.append(kwargs.get('backend'))
        return real_code(*args, **kwargs)

    with jt.no_grad(), jt.flag_scope(use_cuda=1, keep_graph=0):
        q = jt.ones((1, 1, 2, 16), dtype='float32')
        k = jt.ones((1, 1, 2, 16), dtype='float32')
        v = jt.ones((1, 1, 2, 16), dtype='float32')
        g = jt.zeros((1, 1, 2), dtype='float32')
        beta = jt.full((1, 1, 2), 0.5, dtype='float32')
        state0 = jt.zeros((1, 2, 16, 16), dtype='float32')
        x = jt.linspace(-3.0, 3.0, 32).float32()
        with mock.patch.object(jt, 'code', side_effect=traced_code):
            out1, st1 = gated_delta.gated_delta_decode(q, k, v, g, beta, state0, output_final_state=True)
            out2, st2 = gated_delta.gated_delta_decode(q, k, v, g, beta, state0, output_final_state=False)
            act = hard_activation.hard_activation(x, 'hardswish')
        for t in (out1, st1, out2, act):
            t.sync()
            assert t.location() == 'device'
        assert st2 is None
        assert seen_backends == ['rocm', 'rocm', 'rocm']
