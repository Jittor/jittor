"""Optional source-owned narrow FlashAttention with recomputing backward.

Only the fused precision policy admits this provider. Explicit math SDPA and
native strict attention retain the FP32 probability products and row owner.
"""
from functools import lru_cache
import fcntl
import hashlib
import json
import math
import re
from pathlib import Path

import jittor as jt
from jittor._core.flags import _output_requires_grad
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.backend_libraries import get_library_ops
from jittor.nn.functional.attention import (
    _attention_probabilities, _attention_gradients, _expand_heads, _opmath_scope,
    _softmax_precision, _reduce_broadcast_gradient,
)
from . import triton_causal as compiler


_ABI = 'hcu-flash-training-v3-split-buffer'
# On gfx928 Triton lowers `tt.pointer_range=32` pointers to buffer_load/store
# with a 32-bit SRD range (`num_records = 0xFFFFFFF8`, 4 GiB - 8 B), which
# silently drops writes at >= 2**31 bf16/fp16 elements (or >= 2**30 fp32
# elements) even when the kernel computes int64 offsets. Keep this attribute
# only while `_geometry()` / `_layout()` (and hipblas_triton_causal_op.cc)
# enforce spans strictly within `_MAX_BUFFER_BYTES` (removing it unconditionally
# regresses D=128 causal fwd/dq/dkdv by ~3-6% on gfx928). Any future widening
# beyond `_MAX_BUFFER_BYTES` must omit `tt.pointer_range=32`.
_MAX_BUFFER_BYTES = (1 << 32) - 8


def _layout(t):
    strides = t._storage_strides()
    # Include offsets computed for masked rows, not just live elements.
    extents = list(t.shape)
    extents[2] += 127
    return (strides[-1] == 1 and all(0 <= s <= 2147483647 for s in strides)
            and sum((n-1)*s for n,s in zip(extents,strides)) <= 2147483647 // 2)


def _geometry(q,k,v,attn_mask,dropout_p,is_causal,scale,allow_reduced_precision,enable_gqa):
    if (not allow_reduced_precision or attn_mask is not None or dropout_p != 0
            or not jt.flags.use_cuda or (jt.flags.amp_reg and not torch_autocast_active()) or jt.core.graph_capture_active()
            or not _output_requires_grad(q,k,v)
            or not all(isinstance(t,jt.Var) and t.ndim == 4 and t.dtype == q.dtype for t in (q,k,v))
            or dtype_name(q.dtype) not in ('float16','bfloat16')):
        return None
    b,h,m,d = q.shape
    bk,hk,n,dk = k.shape
    if (k.shape != v.shape or b != bk or d != dk or d not in (64,128,256)
            or min(b,h,hk,m,n) <= 0 or max(m,n)>4096 or h%hk
            or (not enable_gqa and h != hk) or b*h>65535
            or max(b*h*(m+127)*d, b*hk*(n+127)*d)>2147483647//2
            or b*h*(m+127)*4>_MAX_BUFFER_BYTES
            or not all(_layout(t) for t in (q,k,v))):
        return None
    sf = 1/math.sqrt(d) if scale is None else scale
    # Restrict scaling to the ordinary fused attention regime.
    if type(sf) not in (int,float) or not 0 < sf <= 1:
        return None
    backend,device = jt.core.dispatch_context([q,k,v])
    if (backend!='rocm' or device<0 or compiler._device_arch(device)!='gfx928'
            or not hasattr(get_library_ops('hipblas'),'hipblas_triton_flash_train')):
        return None
    return d, dtype_name(q.dtype), bool(is_causal), float(sf)


@lru_cache(maxsize=32)
def _variant(dim,dtype,causal,root,aligned):
    state=compiler._compiler_state()
    if state is None:
        return None
    triton,target,backend,ASTSource,env_vars,cache_key,HSACOError,_=state
    from . import triton_flash_training_kernel as kernels
    narrow='*bf16' if dtype=='bfloat16' else '*fp16'
    result=[]
    # Keep an unaligned artifact for offset/foreign storage and arbitrary
    # pitches; native launch selects the aligned variant only after checking
    # the live storage addresses and strides. Smaller unaligned tiles limit
    # address-register pressure without requiring vector alignment.
    # For wide causal heads, a 16-key dK/dV owner makes room for a
    # full 64-query tile with four waves. This retains the logical
    # causal traversal while improving query reuse and avoiding spills.
    if aligned:
        if dim == 256:
            configs = ((kernels.flash_attn_fwd_train,32,16,4),
                       (kernels.flash_attn_bwd_preprocess,32,0,4),
                       (kernels.flash_attn_bwd_dkdv,16,16,8),
                       (kernels.flash_attn_bwd_dq,32,16,4))
        else:
            fwd_bn = 64 if dim == 64 and not (causal and dtype == 'float16') else 32
            kv_bm, kv_bn = (64,16) if causal and dim == 128 else (32 if causal else 64,32)
            configs = ((kernels.flash_attn_fwd_train,64,fwd_bn,4),
                       (kernels.flash_attn_bwd_preprocess,64,0,4),
                       (kernels.flash_attn_bwd_dkdv,kv_bm,kv_bn,4),
                       (kernels.flash_attn_bwd_dq,64,32,4))
    else:
        if dim == 256:
            configs = ((kernels.flash_attn_fwd_train,16,16,4),
                       (kernels.flash_attn_bwd_preprocess,32,0,4),
                       (kernels.flash_attn_bwd_dkdv,16,16,8),
                       (kernels.flash_attn_bwd_dq,16,16,4))
        else:
            configs = ((kernels.flash_attn_fwd_train,16,16,4),
                       (kernels.flash_attn_bwd_preprocess,64,0,4),
                       (kernels.flash_attn_bwd_dkdv,16,16,4),
                       (kernels.flash_attn_bwd_dq,16,16,4))
    for fn,bm,bn,warps in configs:
        constants=dict(D=dim,BM=bm)
        if bn:
            constants.update(BN=bn,CAUSAL=causal)
        signature={}
        for name in fn.arg_names:
            if name in constants:
                signature[name]='constexpr'
            elif name in ('Q','K','V','O','DO','DQ','DK','DV'):
                signature[name]=narrow
            elif name in ('L','DELTA'):
                signature[name]='*fp32'
            elif name=='SCALE':
                signature[name]='fp32'
            else:
                signature[name]='i32'
        attrs = {}
        # Safe only while `_geometry()` / `_layout()` keep every byte offset
        # strictly within `_MAX_BUFFER_BYTES` (4 GiB - 8 B).
        for i, name in enumerate(fn.arg_names):
            if signature[name] == narrow:
                attrs[i,] = [['tt.pointer_range', 32]]
                if aligned:
                    attrs[i,].append(['tt.divisibility', 16])
            elif signature[name] == '*fp32' and not aligned:
                attrs[i,] = [['tt.pointer_range', 32]]
            elif aligned and name.endswith(('BS', 'HS', 'RS')):
                attrs[i,] = [['tt.divisibility', 8]]
        source=ASTSource(fn,signature,constexprs=constants,attrs=attrs)
        options=dict(num_warps=warps,num_stages=1,waves_per_eu=1)
        try:
            identity=cache_key(source,backend,backend.parse_options(dict(options)),env_vars())
        except OSError as error:
            compiler._warn_once('Optional HCU training attention toolchain unavailable: '+str(error))
            return None
        # Preprocess is shared by causal and noncausal kernels.
        kernel_causal=causal if bn else False
        digest=hashlib.sha256((_ABI+':'+identity).encode()).hexdigest()
        directory=Path(root)/'rocm_triton_flash_training'/digest
        directory.mkdir(parents=True,exist_ok=True)
        manifest=directory/'kernel.json'
        # Reuse the inference cache payload validation (the digest includes all
        # training ABI/signature and compiler options, not just the tile).
        with (directory/'build.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            artifact=None
            if manifest.is_file():
                try:
                    artifact=compiler._metadata_tuple(directory,json.loads(manifest.read_text()),
                        digest,dim,dtype,0,kernel_causal,bm,bn,warps)
                except (ValueError,OSError) as error:
                    compiler._warn_once('Rebuilding invalid HCU training cache: '+str(error))
            if artifact is None:
                try:
                    kernel=triton.compile(source,target=target,options=options)
                except (triton.CompilationError,HSACOError,triton.OutOfResources) as error:
                    compiler._warn_once('Optional HCU training attention compilation declined: '+str(error))
                    return None
                meta=kernel.metadata
                if (meta.target.arch!='gfx928' or int(meta.target.warp_size)!=64
                        or int(meta.num_warps)!=warps or int(getattr(meta,'num_ctas',1))!=1
                        or bool(getattr(meta,'launch_cooperative_grid',False))
                        or int(getattr(meta,'global_scratch_size',0))!=0
                        or int(getattr(meta,'profile_scratch_size',0))!=0
                        or bool(getattr(meta,'use_rocshmem',False))
                        or bool(getattr(meta,'tensordesc_meta',[])) or not 0<=int(meta.shared)<=65536):
                    compiler._warn_once('Optional HCU training attention requires unsupported launch ABI')
                    return None
                assembly = kernel.asm.get('amdgcn', '')
                # Private segment and VGPR spills require scratch memory; SGPR
                # spills with private_segment_fixed_size == 0 spill into VGPR
                # lanes (v_writelane/v_readlane) with zero scratch traffic.
                for field, expected in (('private_segment_fixed_size', 0),
                                        ('vgpr_spill_count', 0),
                                        ('max_flat_workgroup_size', warps * 64)):
                    if re.findall(r'^\s*\.' + field + r':\s*(\d+)\s*$', assembly, re.M) != [str(expected)]:
                        compiler._warn_once('Optional HCU training attention declined: ' + field)
                        return None
                code=bytes(kernel.asm['hsaco'])
                sha=hashlib.sha256(code).hexdigest()
                payload=dict(abi=compiler._ABI,key=digest,arch='gfx928',dim_tile=dim,dtype=dtype,
                    visit=0,causal=kernel_causal,bm=bm,bn=bn,warps=warps,kernel_name=kernel.name,
                    hsaco_size=len(code),hsaco_sha256=sha,shared=int(meta.shared))
                compiler._atomic_write(directory/('kernel-'+sha+'.hsaco'),code)
                compiler._atomic_write(manifest,(json.dumps(payload,sort_keys=True)+'\n').encode())
                artifact=compiler._metadata_tuple(directory,payload,digest,dim,dtype,0,kernel_causal,bm,bn,warps)
            path,name,_,_,shared=artifact
            result.append((path,name,bn if fn is kernels.flash_attn_bwd_dkdv else bm,shared,warps))
    return tuple(result)


@lru_cache(maxsize=32)
def _artifacts(dim,dtype,causal,root):
    unaligned = _variant(dim,dtype,causal,root,False)
    if unaligned is None:
        return None
    aligned = _variant(dim,dtype,causal,root,True)
    return tuple(zip(unaligned, aligned or unaligned))


def _call(q,k,v,saved,artifacts,scale):
    paths,names,tiles,shared,warps=map(list,zip(*(a for pair in artifacts for a in pair)))
    if saved and not _layout(saved[0]):
        saved = [saved[0].contiguous(), *saved[1:]]
    return get_library_ops('hipblas').hipblas_triton_flash_train(q,k,v,saved,paths,names,tiles,shared,scale,warps)


class _Backward(jt.Function):
    def __init__(self,artifacts,scale,causal,o,lse):
        self.artifacts,self.scale,self.causal=artifacts,scale,causal
        self.o,self.lse=o,lse

    def execute(self,q,k,v,dout):
        self.saved=q,k,v,dout
        with _opmath_scope(q):
            dy=dout.cast(q.dtype)
            if not _layout(dy):
                dy=dy.contiguous()
            return tuple(_call(q,k,v,[self.o,self.lse,dy],self.artifacts,self.scale)[:3])

    def grad(self,hq,hk,hv):
        q,k,v,dout=self.saved
        # Higher derivatives use the differentiable FP32 math formula (the
        # custom first VJP is an approximation of that formula).
        with jt.enable_grad(),_opmath_scope(q):
            wk=_expand_heads(q,_softmax_precision(k),'key')
            wv=_expand_heads(q,_softmax_precision(v),'value')
            p=_attention_probabilities(q,wk,None,self.causal,self.scale)
            dq,dk,dv=_attention_gradients(q,wk,wv,p,dout,self.scale)
            if k.shape[1]!=q.shape[1]:
                b,h,n,d=k.shape
                dk=dk.reshape(b,h,q.shape[1]//h,n,d).sum(2)
                dv=dv.reshape(b,h,q.shape[1]//h,n,d).sum(2)
            first=dq,dk.cast(k.dtype),dv.cast(v.dtype)
            terms=[(x*h).sum() for x,h in zip(first,(hq,hk,hv)) if h is not None]
            return tuple(jt.grad(sum(terms),[q,k,v,dout],retain_graph=True)) if terms else (None,)*4


class _Training(jt.Function):
    def __init__(self,artifacts,scale,causal):
        self.artifacts,self.scale,self.causal=artifacts,scale,causal

    def _run_call(self,q,k,v):
        self.saved=tuple(jt.ops.reshape(t,t.shape) for t in (q,k,v))
        return super()._run_call(q,k,v)

    def execute(self,q,k,v):
        with _opmath_scope(q):
            o,lse=_call(*self.saved,[],self.artifacts[:1],self.scale)
            out=o.permute(0,2,1,3)
            self.o=out.detach()
            self.lse=lse.detach()
            return out

    def grad(self,dout):
        return _Backward(self.artifacts[1:],self.scale,self.causal,self.o,self.lse)(*self.saved,dout)


def supported(q,k,v,*,attn_mask=None,dropout_p=0.0,is_causal=False,scale=None,
              allow_reduced_precision=False,enable_gqa=False):
    geom=_geometry(q,k,v,attn_mask,dropout_p,is_causal,scale,allow_reduced_precision,enable_gqa)
    return (geom is not None and _artifacts(*geom[:3],compiler._cache_root(jt.flags.cache_path)) is not None)


def training(q,k,v,*,attn_mask=None,dropout_p=0.0,is_causal=False,scale=None,
             allow_reduced_precision=False,enable_gqa=False):
    geom=_geometry(q,k,v,attn_mask,dropout_p,is_causal,scale,allow_reduced_precision,enable_gqa)
    if geom is None:
        return None
    artifacts=_artifacts(*geom[:3],compiler._cache_root(jt.flags.cache_path))
    if artifacts is None:
        return None
    return _Training(artifacts,geom[3],geom[2])(q,k,v)


def supported_gqa(q,k,v,enable_gqa=True,**kwargs):
    return supported(q,k,v,enable_gqa=True,**kwargs)


def training_gqa(q,k,v,enable_gqa=True,**kwargs):
    return training(q,k,v,enable_gqa=True,**kwargs)
