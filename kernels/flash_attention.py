from __future__ import annotations

import torch
import triton
from triton import language as tl

@triton.jit
def flash_attention_prefill_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    stride_qb, stride_qh, stride_ql,
    stride_kb, stride_kh, stride_kl,
    stride_vb, stride_vh, stride_vl,
    Hq, Hk, Lq, Lk, D, scale,
    CAUSAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M) # (BLOCK_M,)
    offs_d = tl.arange(0, HEAD_DIM) # (HEAD_DIM,)
    mask_q = (offs_m[:, None] < Lq) & (offs_d[None, :] < D) # (BLOCK_M, HEAD_DIM)

    q = tl.load(q_ptr + stride_qb * pid_b + stride_qh * pid_h + stride_ql * offs_m[:, None] + offs_d[None, :], mask=mask_q, other=0.0) # (BLOCK_M, HEAD_DIM)

    m = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32) # (BLOCK_M,)
    l = tl.full((BLOCK_M,), 0.0, dtype=tl.float32) # (BLOCK_M,)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32) # (BLOCK_M, HEAD_DIM)

    group_id = pid_h // (Hq // Hk)  # kv head idx
    k_offs = stride_kb * pid_b + stride_kh * group_id + offs_d[None, :]
    v_offs = stride_vb * pid_b + stride_vh * group_id + offs_d[None, :]
    max_kv_start = tl.minimum(Lk, (pid_m + 1) * BLOCK_M + Lk - Lq) if CAUSAL else Lk

    for kv_start in range(0, max_kv_start, BLOCK_N):
        offs_n = kv_start + tl.arange(0, BLOCK_N)
        mask_kv = (offs_n[:, None] < Lk) & (offs_d[None, :] < D)
        k_blk = tl.load(k_ptr + k_offs + stride_kl * offs_n[:, None], mask=mask_kv, other=0.0) # (BLOCK_N, HEAD_DIM)
        v_blk = tl.load(v_ptr + v_offs + stride_vl * offs_n[:, None], mask=mask_kv, other=0.0) # (BLOCK_N, HEAD_DIM)

        s_blk = tl.dot(q, tl.trans(k_blk)) * scale # (BLOCK_M, BLOCK_N)
        if CAUSAL:
            s_blk = tl.where((offs_n[None, :] <= Lk - Lq + offs_m[:, None]) & (offs_n[None, :] < Lk), s_blk, float("-inf"))
        else:
            s_blk = tl.where(offs_n[None, :] < Lk, s_blk, float("-inf"))

        m_blk = tl.max(s_blk, axis=1) # (BLOCK_M,)
        m_new = tl.maximum(m, m_blk) # (BLOCK_M,)
        alpha = tl.exp(m - m_new) # (BLOCK_M,)
        p_delta = tl.exp(s_blk - m_new[:, None]) # (BLOCK_M, BLOCK_N)
        l_delta = tl.sum(p_delta, axis=1) # (BLOCK_M,)
        acc_delta = tl.dot(p_delta.to(v_blk.dtype), v_blk) # (BLOCK_M, HEAD_DIM)

        m = m_new
        l = l * alpha + l_delta
        acc = acc * alpha[:, None] + acc_delta
    
    out = (acc / l[:, None]).to(q.dtype) # (BLOCK_M, HEAD_DIM)
    tl.store(out_ptr + Hq * Lq * D * pid_b + Lq * D * pid_h + D * offs_m[:, None] + offs_d[None, :], out, mask=mask_q)
    

def triton_flash_attention_prefill(
    q: torch.Tensor,          # (B, H_q, L_q, D)
    k: torch.Tensor,          # (B, H_kv, L_kv, D)
    v: torch.Tensor,          # (B, H_kv, L_kv, D)
    causal: bool = True,      # True 时按 k_pos <= q_pos + (L_kv - L_q) 掩码
    scale: float | None = None,
) -> torch.Tensor:            # (B, H_q, L_q, D)

    B, Hq, Lq, D = q.shape
    _, Hk, Lk, _ = k.shape
    HEAD_DIM = triton.next_power_of_2(D)
    BLOCK_M, BLOCK_N = 64, 64
    if scale is None:
        scale = D ** -0.5
    if q.dtype == torch.float32 and HEAD_DIM >= 128:
        BLOCK_M, BLOCK_N = 32, 32

    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1

    grid = (triton.cdiv(Lq, BLOCK_M), Hq, B)
    out = torch.empty([B, Hq, Lq, D], dtype=q.dtype, device=q.device)
    flash_attention_prefill_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        Hq, Hk, Lq, Lk, D, scale,
        CAUSAL=causal,
        HEAD_DIM=HEAD_DIM,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )

    return out