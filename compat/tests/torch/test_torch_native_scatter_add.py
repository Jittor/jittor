"""The reducing SetitemOp shortcut preserves the public scatter owner."""
import numpy as np
import pytest
import torch
import jittor as jt
from jittor._runtime.dispatch import override_kernel, try_dispatch
from jittor._runtime.fallback import forbid_backend_fallbacks


pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm or not torch.cuda.is_available(),
                               reason="ROCm accelerator required")


def _values(t):
    return t.detach().float().cpu().numpy() if t.dtype == torch.bfloat16 else t.detach().cpu().numpy()


@pytest.mark.parametrize('shape,axis,width,layout', [
    ((23,), 0, 13, 'dense'), ((13, 41), -1, 21, 'strided-index'),
    ((3, 9, 17), 1, 5, 'strided-source'), ((2, 3, 7, 11), -1, 8, 'dense')])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16, torch.int64])
def test_reducing_builder_ordinary_storage(shape, axis, width, layout, dtype):
    rng = np.random.default_rng(21)
    d=axis%len(shape); ishape=list(shape);ishape[d]=width
    x0=rng.integers(-4,5,size=shape,dtype=np.int64)
    data=rng.integers(-4,5,size=ishape,dtype=np.int64)
    if dtype==torch.int64:
        x0+=(1<<52);data+=(1<<40)
    raw=rng.integers(0,shape[d],size=ishape,dtype=np.int64)
    raw.reshape(-1)[::7]-=shape[d]
    ref=x0.copy();coords=list(np.indices(ishape));coords[d]=raw
    np.add.at(ref,tuple(coords),data)
    with torch.no_grad(), forbid_backend_fallbacks():
        x=torch.tensor(x0,device='cuda',dtype=dtype)
        ids=torch.tensor(np.repeat(raw,2,axis=-1) if layout=='strided-index' else raw,device='cuda')
        src=torch.tensor(np.repeat(data,2,axis=-1) if layout=='strided-source' else data,device='cuda',dtype=dtype)
        if layout=='strided-index':ids=ids[...,::2]
        if layout=='strided-source':src=src[...,::2]
        direct=jt.core._jt_scatter_add_update(x.clone(),axis,ids,src)
        assert direct is not NotImplemented and type(direct) is torch.Tensor
        y=x.clone();assert y.scatter_add_(axis,ids,src) is y
        for out in (direct,y):
            assert out.dtype==dtype and out.device==x.device
            assert out.sync(True).location()=='device'
            np.testing.assert_array_equal(_values(out),ref)
        np.testing.assert_array_equal(_values(x),x0)
        # Compare against the true unchanged public path, not a substitute.
        shortcut=try_dispatch._native_scatter_add
        try:
            try_dispatch._native_scatter_add=None
            old=x.clone();old.scatter_add_(axis,ids,src)
            np.testing.assert_array_equal(_values(old),ref)
        finally:try_dispatch._native_scatter_add=shortcut


def test_reducing_builder_grad_and_pending_alias_snapshots():
    ids_np=np.array([[1,0,1],[0,2,1]],dtype=np.int64)
    with forbid_backend_fallbacks():
        x=torch.tensor([[1.,2.,3.],[4.,5.,6.]],device='cuda',requires_grad=True)
        src=torch.tensor([[6.,4.,2.],[3.,1.,5.]],device='cuda',requires_grad=True)
        ids=torch.tensor(ids_np,device='cuda');w=torch.tensor([[1.,2.,3.],[7.,8.,9.]],device='cuda')
        y=x.scatter_add(1,ids,src);gx,gs=torch.autograd.grad((y*w).sum(),(x,src))
        np.testing.assert_array_equal(_values(gx),_values(w))
        np.testing.assert_array_equal(_values(gs),np.take_along_axis(_values(w),ids_np,axis=1))
        shortcut=try_dispatch._native_scatter_add
        def alias_trajectory(native):
            try_dispatch._native_scatter_add=shortcut if native else None
            base=torch.arange(16,dtype=torch.float32,device='cuda').reshape(2,8).clone()
            view=base[:,2:5];other=base[:,1:6];before=other*2
            version=view._version
            assert view.scatter_add_(1,ids,src.detach()) is view
            return (_values(base),_values(view),_values(other),_values(before),view._version-version)
        try:
            with torch.no_grad():old,new=alias_trajectory(False),alias_trajectory(True)
            for a,b in zip(old,new):np.testing.assert_array_equal(a,b)
        finally:try_dispatch._native_scatter_add=shortcut


def test_reducing_builder_rejects_custom_owner_and_invalid_spelling(monkeypatch):
    with forbid_backend_fallbacks(),torch.no_grad():
        x=torch.zeros((2,3),device='cuda');ids=torch.tensor([[0,1],[2,1]],device='cuda');src=torch.ones((2,2),device='cuda')
        fast=jt.core._jt_scatter_add_update
        assert fast(x,True,ids,src) is NotImplemented
        assert fast(x,3,ids,src) is NotImplemented
        assert fast(x,1,ids.float(),src) is NotImplemented
        assert fast(x,1,ids,src[:,0:1]) is NotImplemented
        assert fast(x,1,ids.cpu(),src) is NotImplemented
        seen=[]
        def provider(x,axis,indices,value,reduce):
            seen.append((axis,reduce));return torch.full_like(x,9)
        with override_kernel('tensor.scatter','rocm',provider):
            assert fast(x,1,ids,src) is NotImplemented
            x.scatter_add_(1,ids,src)
            np.testing.assert_array_equal(_values(x),np.full((2,3),9))
        assert seen==[(1,'add')]
        original=torch.Tensor.setitem
        def custom(self,*args,**kwargs):
            seen.append('custom method');return original(self,*args,**kwargs)
        monkeypatch.setattr(torch.Tensor,'setitem',custom)
        assert fast(x,1,ids,src) is NotImplemented
        x.scatter_add_(1,ids,src);assert seen[-1]=='custom method'


def test_reducing_builder_step_capture_has_live_indices():
    with forbid_backend_fallbacks(),torch.no_grad():
        def operation(x, ids, src):
            out=x.clone();out.scatter_add_(1,ids,src);return out
        step=jt.capture_step(operation,record=False)
        try:
            for k in range(6):
                raw=np.array([[k%3,(k+1)%3],[2,k%3]],np.int64)
                source=np.full((2,2),k+1,np.float32)
                ref=np.zeros((2,3),np.float32);np.add.at(ref,(np.arange(2)[:,None],raw),source)
                actual=step(torch.zeros((2,3),device='cuda'),torch.tensor(raw,device='cuda'),torch.tensor(source,device='cuda'))
                np.testing.assert_array_equal(_values(actual),ref)
            assert step.refused is None and step.stats['replayed']>0
        finally:step.invalidate()
