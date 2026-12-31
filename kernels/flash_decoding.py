from __future__ import annotations

import torch
import triton
from triton import language as tl

from .paged_attention import triton_paged_attention_decode


@triton.jit
def flash_decoding_stage1_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    seq_lens_ptr,
    block_tables_ptr,
    mid_m_ptr,
    mid_l_ptr,
    mid_acc_ptr,
    stride_q_b,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_bt_b,
    H_q,
    H_kv,
    num_splits,
    scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_b = tl.arange(0, BLOCK_SIZE)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(q_ptr + pid_b * stride_q_b + pid_h * stride_q_h + offs_d).to(tl.float32)

    m = float("-inf")
    l = 0.0
    acc = tl.zeros([HEAD_DIM], tl.float32)

    seq_len = tl.load(seq_lens_ptr + pid_b)
    num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
    blocks_per_split = tl.cdiv(num_blocks, num_splits)
    blk_start = pid_s * blocks_per_split
    blk_end = tl.minimum(blk_start + blocks_per_split, num_blocks)

    group_id = pid_h // (H_q // H_kv)
    kv_offs = group_id * stride_kv_h + offs_b[:, None] * stride_kv_slot + offs_d[None, :]
    bt_row = block_tables_ptr + pid_b * stride_bt_b

    for blk_idx in range(blk_start, blk_end):
        slot_mask = (blk_idx * BLOCK_SIZE + offs_b) < seq_len
        physical = tl.load(bt_row + blk_idx).to(tl.int64)
        offs_kv = physical * stride_kv_blk + kv_offs

        k_blk = tl.load(k_cache_ptr + offs_kv, mask=slot_mask[:, None], other=0.0).to(tl.float32)
        v_blk = tl.load(v_cache_ptr + offs_kv, mask=slot_mask[:, None], other=0.0).to(tl.float32)

        s_blk = tl.sum(q[None, :] * k_blk, axis=1) * scale
        s_blk = tl.where(slot_mask, s_blk, float("-inf"))

        m_blk = tl.max(s_blk, axis=0)
        m_new = tl.maximum(m, m_blk)
        alpha = tl.exp(m - m_new)
        p_blk = tl.exp(s_blk - m_new)

        m = m_new
        l = l * alpha + tl.sum(p_blk, axis=0)
        acc = acc * alpha + tl.sum(p_blk[:, None] * v_blk, axis=0)

    # mid_m / mid_l: (B, H_q, num_splits); mid_acc: (B, H_q, num_splits, HEAD_DIM)
    mid_scalar_idx = (pid_b * H_q + pid_h) * num_splits + pid_s
    tl.store(mid_m_ptr + mid_scalar_idx, m)
    tl.store(mid_l_ptr + mid_scalar_idx, l)
    tl.store(mid_acc_ptr + mid_scalar_idx * HEAD_DIM + offs_d, acc)


@triton.jit
def flash_decoding_stage2_kernel(
    mid_m_ptr,
    mid_l_ptr,
    mid_acc_ptr,
    out_ptr,
    H_q,
    num_splits,
    HEAD_DIM: tl.constexpr,
    SPLIT_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_s = tl.arange(0, SPLIT_SIZE)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_s = offs_s < num_splits

    base_scalar = (pid_b * H_q + pid_h) * num_splits
    m_s = tl.load(mid_m_ptr + base_scalar + offs_s, mask=mask_s, other=float("-inf")) # (SPLIT_SIZE,)
    l_s = tl.load(mid_l_ptr + base_scalar + offs_s, mask=mask_s, other=0.0) # (SPLIT_SIZE,)
    acc_s = tl.load(
        mid_acc_ptr + (base_scalar + offs_s[:, None]) * HEAD_DIM + offs_d[None, :],
        mask=mask_s[:, None],
        other=0.0,
    ) # (SPLIT_SIZE, HEAD_DIM)

    m_global = tl.max(m_s, axis=0) # (1,)
    w = tl.exp(m_s - m_global)  # 空分片与越界分片 m_s=-inf -> w=0.0, (SPLIT_SIZE,)
    l_global = tl.sum(l_s * w, axis=0) # (1,)
    acc_global = tl.sum(acc_s * w[:, None], axis=0) # (HEAD_DIM,)

    out = acc_global / l_global # (HEAD_DIM,)
    tl.store(out_ptr + (pid_b * H_q + pid_h) * HEAD_DIM + offs_d, out)


def _choose_num_splits(B: int, H_q: int, max_num_blocks: int, device: torch.device) -> int:
    """根据 GPU SM 数量与最大页块数启发式选择 Split-K 分片数（纯 CPU 计算，零同步）。"""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    total_programs = B * H_q
    if total_programs >= num_sms * 2 or max_num_blocks < 8:
        return 1

    # 目标喂饱约 2~4x SM（藏访存延迟），同时保证每片至少分到 4 个 KV Block
    target = (num_sms * 4 + total_programs - 1) // total_programs
    max_useful = max(1, max_num_blocks // 4)
    splits = min(target, max_useful, 64)
    # 向上/向下贴近 2 的幂，避免 Stage 2 padding 浪费
    p = 1
    while p * 2 <= splits:
        p *= 2
    return p


def triton_flash_decoding(
    q: torch.Tensor,               # (B, H_q, D)
    k_cache: torch.Tensor,         # (num_blocks, block_size, H_kv, D)
    v_cache: torch.Tensor,         # (num_blocks, block_size, H_kv, D)
    block_tables: torch.Tensor,    # (B, max_num_blocks) int32/int64
    seq_lens: torch.Tensor,        # (B,) int32/int64
    scale: float | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:                 # (B, H_q, D)
    B, H_q, HEAD_DIM = q.shape
    _, BLOCK_SIZE, H_kv, _ = k_cache.shape
    assert HEAD_DIM == triton.next_power_of_2(HEAD_DIM)
    assert BLOCK_SIZE == triton.next_power_of_2(BLOCK_SIZE)
    assert H_q % H_kv == 0
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and block_tables.stride(-1) == 1
    assert k_cache.stride() == v_cache.stride()
    assert seq_lens.is_contiguous()

    if scale is None:
        scale = HEAD_DIM ** -0.5

    if num_splits is None:
        num_splits = _choose_num_splits(B, H_q, block_tables.shape[1], q.device)

    # 无需切分时直接走 M6-A 单阶段 Kernel，零额外中间显存与 Stage 2 开销
    if num_splits <= 1:
        return triton_paged_attention_decode(q, k_cache, v_cache, block_tables, seq_lens, scale=scale)

    mid_m = torch.empty((B, H_q, num_splits), device=q.device, dtype=torch.float32)
    mid_l = torch.empty((B, H_q, num_splits), device=q.device, dtype=torch.float32)
    mid_acc = torch.empty((B, H_q, num_splits, HEAD_DIM), device=q.device, dtype=torch.float32)
    out = torch.empty((B, H_q, HEAD_DIM), device=q.device, dtype=q.dtype)

    flash_decoding_stage1_kernel[(B, H_q, num_splits)](
        q,
        k_cache,
        v_cache,
        seq_lens,
        block_tables,
        mid_m,
        mid_l,
        mid_acc,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_tables.stride(0),
        H_q,
        H_kv,
        num_splits,
        scale,
        HEAD_DIM=HEAD_DIM,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )

    SPLIT_SIZE = triton.next_power_of_2(num_splits)
    flash_decoding_stage2_kernel[(B, H_q)](
        mid_m,
        mid_l,
        mid_acc,
        out,
        H_q,
        num_splits,
        HEAD_DIM=HEAD_DIM,
        SPLIT_SIZE=SPLIT_SIZE,
        num_warps=4,
    )

    return out
