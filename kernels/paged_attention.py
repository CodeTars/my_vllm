from __future__ import annotations

import torch
import triton
from triton import language as tl


@triton.jit
def paged_attention_decode_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    seq_lens_ptr,
    block_tables_ptr,
    out_ptr,
    stride_q_b,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_bt_b,
    H_q,
    H_kv,
    scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)  # 序列号
    pid_h = tl.program_id(1)  # Query 头号

    offs_b = tl.arange(0, BLOCK_SIZE)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(q_ptr + pid_b * stride_q_b + pid_h * stride_q_h + offs_d)  # (HEAD_DIM,)
    dtype = q.dtype
    q = q.to(tl.float32)

    m = float("-inf")
    l = 0.0
    acc = tl.zeros([HEAD_DIM], tl.float32)

    seq_len = tl.load(seq_lens_ptr + pid_b)
    num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
    group_id = pid_h // (H_q // H_kv)  # kv head idx

    kv_offs = group_id * stride_kv_h + offs_b[:, None] * stride_kv_slot + offs_d[None, :]
    bt_row = block_tables_ptr + pid_b * stride_bt_b

    for blk_idx in range(0, num_blocks):
        slot_mask = (blk_idx * BLOCK_SIZE + offs_b) < seq_len
        physical = tl.load(bt_row + blk_idx).to(tl.int64)
        offs_kv = physical * stride_kv_blk + kv_offs # (BLOCK_SIZE, HEAD_DIM)

        k_blk = tl.load(k_cache_ptr + offs_kv, mask=slot_mask[:, None], other=0.0).to(tl.float32)
        v_blk = tl.load(v_cache_ptr + offs_kv, mask=slot_mask[:, None], other=0.0).to(tl.float32)

        s_blk = tl.sum(q[None, :] * k_blk, axis=1) * scale  # (BLOCK_SIZE,)
        s_blk = tl.where(slot_mask, s_blk, float("-inf"))
        m_blk = tl.max(s_blk, axis=0)
        p_blk = tl.exp(s_blk - m_blk)  # (BLOCK_SIZE,)
        acc_blk = tl.sum(p_blk[:, None] * v_blk, axis=0)  # (HEAD_DIM,)
        l_blk = tl.sum(p_blk, axis=0)

        m_new = tl.maximum(m, m_blk)
        alpha = tl.exp(m - m_new)
        beta = tl.exp(m_blk - m_new)

        m = m_new
        l = l * alpha + l_blk * beta
        acc = acc * alpha + acc_blk * beta

    out = (acc / l).to(dtype)
    tl.store(out_ptr + pid_b * H_q * HEAD_DIM + pid_h * HEAD_DIM + offs_d, out)


def triton_paged_attention_decode(
    q: torch.Tensor,            # (B, H_q, D)
    k_cache: torch.Tensor,      # (num_blocks, block_size, H_kv, D)
    v_cache: torch.Tensor,      # (num_blocks, block_size, H_kv, D)
    block_tables: torch.Tensor, # (B, max_num_blocks) int32/int64
    seq_lens: torch.Tensor,     # (B,) int32/int64
    scale: float | None = None, # 默认 D ** -0.5
) -> torch.Tensor:              # (B, H_q, D)

    B, H_q, HEAD_DIM = q.shape
    _, BLOCK_SIZE, H_kv, _ = k_cache.shape
    assert HEAD_DIM == triton.next_power_of_2(HEAD_DIM)
    assert BLOCK_SIZE == triton.next_power_of_2(BLOCK_SIZE)
    assert H_q % H_kv == 0
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and block_tables.stride(-1) == 1
    assert k_cache.stride() == v_cache.stride()
    assert seq_lens.is_contiguous()

    grid = (B, H_q)
    out = torch.empty((B, H_q, HEAD_DIM), device=q.device, dtype=q.dtype)
    if scale is None:
        scale = HEAD_DIM ** -0.5

    paged_attention_decode_kernel[grid](
        q,
        k_cache,
        v_cache,
        seq_lens,
        block_tables,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_tables.stride(0),
        H_q,
        H_kv,
        scale,
        HEAD_DIM=HEAD_DIM,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )

    return out
