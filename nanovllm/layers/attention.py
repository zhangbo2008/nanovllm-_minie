import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl

from nanovllm.utils.context import get_context

try:
    from flash_attn import flash_attn_varlen_func as _fa_varlen_func, flash_attn_with_kvcache as _fa_with_kvcache
    _HAS_FLASH_ATTN = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
except ImportError:
    _fa_varlen_func = _fa_with_kvcache = None
    _HAS_FLASH_ATTN = False


def _sdpa_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                      softmax_scale=None, causal=False, block_table=None, **kwargs):
    """Prefill fallback via PyTorch SDPA for GPUs without FlashAttention (e.g. V100 / sm70)."""
    Tq, Hq, D = q.shape
    Hkv = k.shape[2] if block_table is not None else k.shape[1]
    if softmax_scale is None:
        softmax_scale = D ** -0.5
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    out = torch.empty_like(q)
    block_size = k.shape[1] if block_table is not None else None
    for i in range(len(cu_q) - 1):
        qs, qe = cu_q[i], cu_q[i + 1]
        ks, ke = cu_k[i], cu_k[i + 1]
        q_len, k_len = qe - qs, ke - ks
        if q_len == 0:
            continue
        if block_table is not None:
            nblk = (k_len + block_size - 1) // block_size
            ids = block_table[i, :nblk].long()
            k_i = k[ids].reshape(-1, Hkv, D)[:k_len]
            v_i = v[ids].reshape(-1, Hkv, D)[:k_len]
        else:
            k_i, v_i = k[ks:ke], v[ks:ke]
        q_i = q[qs:qe].transpose(0, 1).unsqueeze(0)
        k_i = k_i.transpose(0, 1).unsqueeze(0)
        v_i = v_i.transpose(0, 1).unsqueeze(0)
        if Hkv != Hq:
            rep = Hq // Hkv
            k_i = k_i.repeat_interleave(rep, dim=1)
            v_i = v_i.repeat_interleave(rep, dim=1)
        if causal and q_len != k_len:
            mask = torch.ones(q_len, k_len, dtype=torch.bool, device=q.device).tril_(diagonal=k_len - q_len)
            o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, attn_mask=mask, scale=softmax_scale)
        else:
            o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=bool(causal), scale=softmax_scale)
        out[qs:qe] = o_i.squeeze(0).transpose(0, 1).to(out.dtype)
    return out


@triton.jit
def _paged_decode_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, out_ptr,
    block_table_ptr, cache_seqlens_ptr,
    stride_q_b, stride_q_h,
    stride_k_blk, stride_k_tok, stride_k_head,
    stride_v_blk, stride_v_tok, stride_v_head,
    stride_bt_b,
    stride_o_b, stride_o_h,
    softmax_scale,
    Hq: tl.constexpr,
    Hkv: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOTAL_STEPS: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_h = pid_h // (Hq // Hkv)

    cache_len = tl.load(cache_seqlens_ptr + pid_b)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + pid_b * stride_q_b + pid_h * stride_q_h + offs_d).to(tl.float32)

    m_i = -1e30
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    for step in range(0, TOTAL_STEPS):
        offs_n = step * BLOCK_N + tl.arange(0, BLOCK_N)
        valid = offs_n < cache_len
        block_idx = offs_n // BLOCK_SIZE
        slot = offs_n % BLOCK_SIZE
        blk = tl.load(block_table_ptr + pid_b * stride_bt_b + block_idx, mask=valid, other=0).to(tl.int64)
        k_off = blk * stride_k_blk + slot.to(tl.int64) * stride_k_tok + kv_h * stride_k_head
        v_off = blk * stride_v_blk + slot.to(tl.int64) * stride_v_tok + kv_h * stride_v_head
        k = tl.load(k_cache_ptr + k_off[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_cache_ptr + v_off[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)

        scores = tl.sum(k * q[None, :], axis=1) * softmax_scale
        scores = tl.where(valid, scores, -1e30)
        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = acc / tl.where(l_i > 0.0, l_i, 1.0)
    tl.store(out_ptr + pid_b * stride_o_b + pid_h * stride_o_h + offs_d, out.to(q_ptr.dtype.element_ty))


def _triton_with_kvcache(q, k_cache, v_cache, cache_seqlens=None, block_table=None, softmax_scale=None, **kwargs):
    """Single-token decode fallback over paged KV cache via Triton (CUDA-graph safe)."""
    assert q.dim() == 4 and q.shape[1] == 1
    assert block_table is not None and cache_seqlens is not None
    q = q.contiguous()
    out = torch.empty_like(q)
    B, _, Hq, D = q.shape
    Hkv = k_cache.shape[2]
    block_size = k_cache.shape[1]
    if softmax_scale is None:
        softmax_scale = D ** -0.5
    BLOCK_N = 64
    total_steps = (block_table.shape[1] * block_size + BLOCK_N - 1) // BLOCK_N
    _paged_decode_kernel[(B, Hq)](
        q, k_cache, v_cache, out,
        block_table, cache_seqlens,
        q.stride(0), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0),
        out.stride(0), out.stride(2),
        softmax_scale,
        Hq=Hq, Hkv=Hkv, D=D,
        BLOCK_SIZE=block_size, BLOCK_N=BLOCK_N,
        TOTAL_STEPS=total_steps,
        num_warps=4,
    )
    return out


if _HAS_FLASH_ATTN:
    flash_attn_varlen_func, flash_attn_with_kvcache = _fa_varlen_func, _fa_with_kvcache
else:
    flash_attn_varlen_func, flash_attn_with_kvcache = _sdpa_varlen_func, _triton_with_kvcache


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables,
                                        softmax_scale=self.scale, causal=True)
        return o