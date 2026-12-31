from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_kernel(
    x_ptr,
    w_ptr,
    eps,
    out_ptr,
    D,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs_w = tl.arange(0, BLOCK_SIZE)
    offs_x = pid * D + tl.arange(0, BLOCK_SIZE)
    mask = offs_w < D

    x = tl.load(x_ptr + offs_x, mask=mask, other=0.0)
    dtype = x.dtype; x = x.to(tl.float32)
    w = tl.load(w_ptr + offs_w, mask=mask, other=0.0).to(tl.float32)

    var = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    out = x * rstd * w

    tl.store(out_ptr + offs_x, out.to(dtype), mask=mask)


def triton_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    x: (*, D), weight: (D,) -> 返回同形状、同 dtype 的 y
    """
    D = x.shape[-1]
    BLOCK_SIZE = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_SIZE <= 1024 else 8

    grid = (x.numel() // D,)
    x = x.contiguous()
    weight = weight.contiguous()
    out = torch.empty_like(x) # (M, D)
    rmsnorm_kernel[grid](x, weight, eps, out, D, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    return out
    

@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    eps,
    h_ptr,
    y_ptr,
    D,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs_w = tl.arange(0, BLOCK_SIZE)
    offs_x = pid * D + tl.arange(0, BLOCK_SIZE)
    mask = offs_w < D

    x = tl.load(x_ptr + offs_x, mask=mask, other=0.0)
    res = tl.load(res_ptr + offs_x, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs_w, mask=mask, other=0.0).to(tl.float32)

    h = x + res
    dtype = h.dtype
    h = h.to(tl.float32)

    var = tl.sum(h * h, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    y = h * rstd * w

    tl.store(h_ptr + offs_x, h, mask=mask)
    tl.store(y_ptr + offs_x, y.to(dtype), mask=mask)


def triton_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    x: (*, D), residual: (*, D), weight: (D,)
    计算 h = x + residual, y = RMSNorm(h, weight, eps)
    返回 (y, h)，均与 x 同形状、同 dtype
    """
    D = x.shape[-1]
    BLOCK_SIZE = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_SIZE <= 1024 else 8

    grid = (x.numel() // D,)
    x = x.contiguous()
    residual = residual.contiguous()
    weight = weight.contiguous()
    h = torch.empty_like(x) # (*, D)
    y = torch.empty_like(x) # (*, D)

    fused_add_rmsnorm_kernel[grid](x, residual, weight, eps, h, y, D, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    return y, h
