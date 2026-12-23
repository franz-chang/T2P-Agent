"""Optional FP32 Gated DeltaNet implementation for PyTorch-only Qwen3.5.
Keep the installed Transformers implementation intact. No changes to model state.
"""
import torch
from torch.nn import functional as F

class _UnitLower(torch.autograd.Function):
    """Return T=(I-A)^-1 for strictly lower triangular A, in 6 levels for 64."""
    @staticmethod
    def forward(ctx, a):
        n = a.size(-1)
        assert n == a.size(-2) and n > 0 and (n & (n-1)) == 0
        flat = a.reshape(-1,n,n)
        result = torch.ones_like(flat[:,0,:]).view(-1,n,1,1)
        w = 2
        while w <= n:
            half = w//2
            # Extract diagonal blocks, then their bottom-left submatrices.
            blocks = flat.view(-1,n//w,w,n//w,w).diagonal(dim1=1,dim2=3).movedim(-1,1)
            lower = blocks[:,:,half:,:half]
            left = result[:,0::2]
            right = result[:,1::2]
            corner = (right @ lower) @ left
            top = torch.cat((left,torch.zeros_like(left)),dim=-1)
            bottom = torch.cat((corner,right),dim=-1)
            result = torch.cat((top,bottom),dim=-2)
            w *= 2
        t = result.reshape_as(a)
        ctx.save_for_backward(t)
        return t

    @staticmethod
    def backward(ctx, grad):
        (t,) = ctx.saved_tensors
        # dT = T dA T, and entries of A on/above the diagonal are constants.
        z = t.transpose(-2,-1)
        return ((z @ grad) @ z).tril(-1)


def chunk_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
               output_final_state=False, use_qk_l2norm_in_kernel=False):
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm, torch_chunk_gated_delta_rule
    if chunk_size != 64 or initial_state is not None or output_final_state:
        return torch_chunk_gated_delta_rule(query,key,value,g,beta,chunk_size,initial_state,
                                           output_final_state,use_qk_l2norm_in_kernel)
    dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    b, length, heads, d = key.shape
    dv = value.shape[-1]
    pad = (-length) % chunk_size
    def prepare(t):
        x = t.transpose(1,2).contiguous().float()
        if pad:
            x = F.pad(x, (0,pad) if x.ndim == 3 else (0,0,0,pad))
        return x.unflatten(2,(-1,chunk_size))
    q = prepare(query) * (d ** -0.5)
    k = prepare(key)
    v = prepare(value)
    rate = prepare(beta).unsqueeze(-1)
    logd = prepare(g).cumsum(-1)
    decay = (logd.unsqueeze(-1) - logd.unsqueeze(-2)).tril().exp().tril()
    kb = k * rate
    trans = _UnitLower.apply(-((kb @ k.transpose(-1,-2))*decay).tril(-1))
    scaled = logd.exp().unsqueeze(-1)
    block_v = trans @ (v * rate)
    feedback = trans @ (kb * scaled)
    weights = ((q @ k.transpose(-1,-2))*decay).tril()
    last = logd[..., -1:]
    k_update = (k * (last-logd).exp().unsqueeze(-1)).transpose(-1,-2)
    carry = last.exp().unsqueeze(-1)
    state = q.new_zeros((b,heads,d,dv))
    # Unbind once. Repeated slicing/scatter of the full sequence in backward
    # can be much more expensive than the per-chunk recurrence.
    pieces = [x.unbind(2) for x in (block_v,feedback,q*scaled,weights,k_update,carry)]
    out = []
    for vj,fj,qj,wj,kj,cj in zip(*pieces):
        diff = vj - fj @ state
        out.append(qj @ state + wj @ diff)
        state = state*cj + kj @ diff
    result = torch.stack(out,dim=2).flatten(2,3)[:,:,:length]
    return result.transpose(1,2).contiguous().to(dtype), None


def switch_rule(model, fast):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
    layers = [m for m in model.modules() if isinstance(m, mod.Qwen3_5GatedDeltaNet)]
    assert len(layers)==24, len(layers)
    for layer in layers:
        if not hasattr(layer, '_original_t2p_chunk'):
            assert layer.chunk_gated_delta_rule is mod.torch_chunk_gated_delta_rule
            layer._original_t2p_chunk = layer.chunk_gated_delta_rule
        layer.chunk_gated_delta_rule = chunk_rule if fast else layer._original_t2p_chunk
