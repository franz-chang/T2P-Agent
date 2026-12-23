"""Qwen3.5 Gated DeltaNet adapted from Hugging Face Transformers (Apache-2.0).
Preserve row reductions from the installed FP32 kernel, optimize its backward.
"""
import torch
from torch.nn import functional as F

class _UnitLower(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        chunk_size=a.size(-1)
        attn=a.clone()
        for i in range(1, chunk_size):
            row = attn[..., i, :i].clone()
            sub = attn[..., :i, :i].clone()
            attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
        ctx.save_for_backward(attn)
        return attn

    @staticmethod
    def backward(ctx, grad):
        (t,) = ctx.saved_tensors
        # dT = T dA T, and entries of A on/above the diagonal are constants.
        z = t.transpose(-2,-1)
        return ((z @ grad) @ z).tril(-1)


def chunk_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm, torch_chunk_gated_delta_rule
    if chunk_size != 64 or initial_state is not None or output_final_state:
        return torch_chunk_gated_delta_rule(query,key,value,g,beta,chunk_size,initial_state,
                                           output_final_state,use_qk_l2norm_in_kernel)
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    attn = _UnitLower.apply(attn)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    blocks = []
    parts = [t.unbind(2) for t in (query, key, value, decay_mask, k_cumdecay, g)]
    for q_i,k_i,v_i,decay_i,k_dec_i,g_i in zip(*parts):
        attn = (q_i @ k_i.transpose(-1,-2) * decay_i).masked_fill_(mask,0)
        v_prime = k_dec_i @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g_i[...,None].exp()) @ last_recurrent_state
        blocks.append(attn_inter + attn @ v_new)
        last_recurrent_state = (
            last_recurrent_state * g_i[..., -1, None, None].exp()
            + (k_i * (g_i[..., -1, None] - g_i).exp()[..., None]).transpose(-1,-2) @ v_new
        )
    core_attn_out = torch.stack(blocks,dim=2)
    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state

def switch_rule(model, fast):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
    layers = [m for m in model.modules() if isinstance(m, mod.Qwen3_5GatedDeltaNet)]
    assert len(layers)==24, len(layers)
    for layer in layers:
        if not hasattr(layer, '_original_t2p_chunk'):
            assert layer.chunk_gated_delta_rule is mod.torch_chunk_gated_delta_rule
            layer._original_t2p_chunk = layer.chunk_gated_delta_rule
        layer.chunk_gated_delta_rule = chunk_rule if fast else layer._original_t2p_chunk
