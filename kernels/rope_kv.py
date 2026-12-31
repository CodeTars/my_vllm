from __future__ import annotations

import torch
import triton
from triton import language as tl

@triton.jit
def fused_rope_kv_write_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    cos_ptr,
    sin_ptr,
    slot_mapping_ptr,
    D,
    H_q,
    H_kv,
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)

    half = D // 2
    offs = tl.arange(0, BLOCK_SIZE) 
    mask = offs < half

    cos = tl.load(cos_ptr + D * pid_t + offs, mask=mask, other=0.0).to(tl.float32) # (BLOCK_SIZE,)
    sin = tl.load(sin_ptr + D * pid_t + offs, mask=mask, other=0.0).to(tl.float32) # (BLOCK_SIZE,)
    q1 = tl.load(q_ptr + H_q * D * pid_t + D * pid_h + offs, mask=mask, other=0.0) # (BLOCK_SIZE,)
    dtype = q1.dtype; q1 = q1.to(tl.float32)
    q2 = tl.load(q_ptr + H_q * D * pid_t + D * pid_h + half + offs, mask=mask, other=0.0).to(tl.float32) # (BLOCK_SIZE,)

    q1_out = (q1 * cos - q2 * sin).to(dtype)
    q2_out = (q1 * sin + q2 * cos).to(dtype)

    tl.store(q_out_ptr + H_q * D * pid_t + D * pid_h + offs, q1_out, mask=mask)
    tl.store(q_out_ptr + H_q * D * pid_t + D * pid_h + half + offs, q2_out, mask=mask)

    if pid_h < H_kv:
        slot = tl.load(slot_mapping_ptr + pid_t).to(tl.int64)
        if slot >= 0:
            k1 = tl.load(k_ptr + H_kv * D * pid_t + D * pid_h + offs, mask=mask, other=0.0).to(tl.float32) # (BLOCK_SIZE,)
            k2 = tl.load(k_ptr + H_kv * D * pid_t + D * pid_h + half + offs, mask=mask, other=0.0).to(tl.float32) # (BLOCK_SIZE,)
            v1 = tl.load(v_ptr + H_kv * D * pid_t + D * pid_h + offs, mask=mask, other=0.0) # (BLOCK_SIZE,)
            v2 = tl.load(v_ptr + H_kv * D * pid_t + D * pid_h + half + offs, mask=mask, other=0.0) # (BLOCK_SIZE,)

            k1_out = (k1 * cos - k2 * sin).to(dtype)
            k2_out = (k1 * sin + k2 * cos).to(dtype)

            tl.store(k_cache_ptr + H_kv * D * slot + D * pid_h + offs, k1_out, mask=mask)
            tl.store(k_cache_ptr + H_kv * D * slot + D * pid_h + half + offs, k2_out, mask=mask)
            tl.store(v_cache_ptr + H_kv * D * slot + D * pid_h + offs, v1, mask=mask)
            tl.store(v_cache_ptr + H_kv * D * slot + D * pid_h + half + offs, v2, mask=mask)


def triton_fused_rope_kv_write(
    q: torch.Tensor,            # (T, H_q, D)
    k: torch.Tensor,            # (T, H_kv, D)
    v: torch.Tensor,            # (T, H_kv, D)
    cos: torch.Tensor,          # (T, D)  前后两半相同
    sin: torch.Tensor,          # (T, D)  前后两半相同
    k_cache: torch.Tensor,      # (num_blocks, block_size, H_kv, D)，原地写入
    v_cache: torch.Tensor,      # (num_blocks, block_size, H_kv, D)，原地写入
    slot_mapping: torch.Tensor, # (T,) int64/int32，-1 表示跳过写入 KV
) -> torch.Tensor:
    """
    对 q 做 RoPE 返回 q_rot: (T, H_q, D)；
    同时对 k 做 RoPE 后按 slot_mapping 原地写入 k_cache，v 直接原地写入 v_cache。
    """

    T, H_q, D = q.shape
    _, H_kv, _ = k.shape
    BLOCK_SIZE = triton.next_power_of_2(D // 2)
    num_warps = 1 if BLOCK_SIZE <= 64 else 2

    grid = (T, H_q)
    q = q.contiguous()
    q_rot = torch.empty_like(q)
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    fused_rope_kv_write_kernel[grid](
        q,
        k.contiguous(),
        v.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        slot_mapping,
        D,
        H_q,
        H_kv,
        q_rot,
        k_cache,
        v_cache,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps
    )

    return q_rot
